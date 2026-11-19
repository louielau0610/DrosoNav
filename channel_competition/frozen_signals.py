"""Change only a single decision's motion background on the executed v37 prefix."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from channel_competition.frozen_comparison import MODELS,object_motion,pooled_background,read
from channel_competition.bio_navigation import model_from_checkpoint


@torch.inference_mode()
def audit(row,intent_seed):
    torch.set_num_threads(1)
    phys = read(Path(row["source"]).with_suffix(".json"))
    trace = read(phys["controller"]["trace"])
    net = model_from_checkpoint(torch.load(MODELS["v37"],map_location="cpu",weights_only=True)).eval()
    state = net.initial(1)
    rng = torch.Generator().manual_seed(phys["seed"]+100003 if intent_seed is None else intent_seed)
    other_rng = torch.Generator()
    third = next(o for o in phys["spec"]["objects"] if o["name"] in ("restart_3","crossing_3"))
    restart = third["name"]=="restart_3"
    onset = third["motion"]["times"][1] if restart else None
    end = phys["true_object_passages"][third["name"]]["first_tail_clear_s"] or phys["elapsed_s"]
    rows = []
    max_error = 0.
    for i,s in enumerate(trace):
        t = s["time_s"]
        ego = torch.tensor([s["observation"]])
        boxes = torch.tensor([s["objects"]])
        dt = round(t-trace[i-1]["time_s"],2) if i else net.p.step_s
        before = state
        other_rng.set_state(rng.get_state())
        base,state,diag = net.step(ego,boxes,state,dt,generator=rng)
        max_error = max(max_error,float(np.abs(base.numpy()[0]-s["command"]).max()))
        if t>end or (restart and t<onset) or third["name"] not in s["evaluation_object_names"]:
            continue
        slot = s["evaluation_object_names"].index(third["name"])
        with patch.object(object_motion,"object_history",pooled_background):
            pooled,_,alternative = net.step(ego,boxes,before,dt,generator=other_rng)
        delta = (base-pooled)[0].tolist()
        local = diag["object_response"][0,slot].item()
        shared = alternative["object_response"][0,slot].item()
        local_contrast = diag["object_motion_contrast"][0,slot].item()
        shared_contrast = alternative["object_motion_contrast"][0,slot].item()
        rows.append(dict(t=t,local=local,shared=shared,local_contrast=local_contrast,shared_contrast=shared_contrast,
                         forward_delta=delta[0],turn_delta=delta[1]))
    if max_error>1e-5:
        raise ValueError(f"Frozen command replay deviated by {max_error}")
    def describe(samples):
        return dict(decisions=len(samples),local_peak=max((r["local"] for r in samples),default=None),
            shared_peak=max((r["shared"] for r in samples),default=None),
            local_first_s=next((r["t"] for r in samples if r["local"]>1e-4),None),
            shared_first_s=next((r["t"] for r in samples if r["shared"]>1e-4),None),
            target_suppressed=sum(r["local"]-r["shared"]>1e-4 for r in samples),
            max_forward_delta=max((abs(r["forward_delta"]) for r in samples),default=None),
            max_turn_delta=max((abs(r["turn_delta"]) for r in samples),default=None))
    return dict(target=third["name"],onset_s=onset,visible_until_clear=describe(rows),
                first_1p5s=describe([r for r in rows if r["t"]<onset+1.5]) if restart else None,
                prefix_command_max_error=max_error,rows=rows)


if __name__=="__main__":
    from channel_competition.frozen_comparison import ARCHIVE,MOTION_CASES,RUN,conditions,reference,save_json
    archive = read(ARCHIVE)
    panel = conditions(archive)
    results = {k:audit(reference(archive,panel,"v37",k),panel[k][1]) for k in MOTION_CASES}
    save_json(RUN/"signals.json",results)

