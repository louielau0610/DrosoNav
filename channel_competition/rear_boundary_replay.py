"""Reproduce native decisions, then exchange rear distances from the same state and sampled intention noise."""
import argparse

import numpy as np
import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.rear_boundary_study import (
    DT, PREFIXES, REPORT, RUN, WEIGHT, contexts, exchange, read, save_json)

MODES = ("all","body","other","visibility","continuous")


def describe(net, action, diag):
    pop = diag["local_goal_population"][0]
    return dict(command=action[0].tolist(), forward_projection=diag["goal_alignment"].item(),
                rear_mass=pop[net.directions[:,0]<-.01].sum().item(), intent=diag["intent"].item(),
                resultant=diag["local_goal_resultant"][0].tolist())


@torch.inference_mode()
def replay():
    torch.set_num_threads(1)
    net = model_from_checkpoint(torch.load(WEIGHT,map_location="cpu",weights_only=True)).eval()
    results = {}
    with np.load(PREFIXES) as pack:
        for k,c in contexts().items():
            state = net.initial(1)
            rng = torch.Generator().manual_seed(c["seed"]+100)
            src = {f:pack[k+"_"+f] for f in ("ticks","ego","boxes","x","command")}
            reverse = c["reverse"]
            landmarks = {2:"start",reverse-50:"before",reverse-25:"before_half",reverse:"reverse",
                         reverse+25:"after_half",reverse+50:"after",reverse+100:"after_two"}
            results[k] = {}
            for tick,obs,boxes,x,command in zip(src["ticks"],src["ego"],src["boxes"],src["x"],src["command"],strict=True):
                ego = torch.from_numpy(obs)[None]
                obj = torch.from_numpy(boxes)[None]
                previous = state
                draw = rng.get_state()
                act,state,neural = net.step(ego,obj,previous,net.p.step_s,generator=rng)
                np.testing.assert_allclose(act[0].numpy(),command,atol=1e-5,rtol=0)
                if tick not in landmarks:
                    continue
                alternate = float((x-np.float32(c["observed_rear_limit"]))/np.float32(10.))
                trial = {"native":describe(net,act,neural)}
                for mode in MODES:
                    fork = torch.Generator()
                    fork.set_state(draw)
                    action,_,diag = exchange(net,net.step,mode,alternate,ego,obj,previous,net.p.step_s,None,fork)
                    trial[mode] = describe(net,action,diag)
                    if mode == "body":
                        orig,changed = neural["local_body_field"][0],diag["local_body_field"][0]
                        trial["changed_range_rays"] = int(torch.count_nonzero(orig[0]!=changed[0]))
                        trial["changed_hit_rays"] = int(torch.count_nonzero(orig[4]!=changed[4]))
                if tick == reverse:
                    trial["rear_distance_m"] = float(ego[0,11]*10.)
                    trial["alternate_rear_distance_m"] = alternate*10.
                    trial["intermediate_body"] = {}
                    original_limit = c["spec"]["limits"][0]
                    for fraction in (.25,.5,.75):
                        limit = original_limit + fraction*(c["observed_rear_limit"]-original_limit)
                        value = float((x-np.float32(limit))/np.float32(10.))
                        fork = torch.Generator()
                        fork.set_state(draw)
                        action,_,diag = exchange(net,net.step,"body",value,ego,obj,previous,net.p.step_s,None,fork)
                        trial["intermediate_body"][str(fraction)] = dict(command=action[0].tolist(),
                            changed_hit_rays=int(torch.count_nonzero(diag["local_body_field"][:,4]!=neural["local_body_field"][:,4])))
                trial["t_s"] = float(tick*DT)
                results[k][landmarks[tick]] = trial
    return results


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-archive",action="store_true")
    args=parser.parse_args()
    results=replay()
    if args.verify_archive:
        expected=read(REPORT)["same_state"]
        for k,windows in results.items():
            for window,trial in windows.items():
                for mode in ("native",*MODES):
                    np.testing.assert_allclose(trial[mode]["command"],expected[k][window][mode]["command"],
                                               atol=1e-5,rtol=0)
                for fraction,entry in trial.get("intermediate_body",{}).items():
                    np.testing.assert_allclose(entry["command"],expected[k][window]["intermediate_body"][fraction]["command"],
                                               atol=1e-5,rtol=0)
        print(f"{sum(map(len,results.values()))} decision states with six commands each, plus {3*len(results)} intermediate commands matched.")
    else:
        RUN.mkdir(parents=True,exist_ok=True)
        save_json(RUN/"replay.json",results)
