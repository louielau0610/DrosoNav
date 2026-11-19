"""Save the new policy's decision traces and the first-wall timing comparison."""
from pathlib import Path

import numpy as np
import torch

from channel_competition.object_motion_report import export_decisions
from channel_competition.passage_response_learning import decisions


def reference_traces(output,result):
    # These older actors have different neural diagnostics. Save their original
    # observations and commands without padding in fields from the new actor.
    bundle,meta = {},{}
    for name,model,key,rows in (("v35_four_c","v35","four_c",result["fresh_episodes"]["v35"]),
                                ("v15_cross","v15","cross",result["family_reference_episodes"]["v15"])):
        row = rows[key]
        trace = decisions(row)
        for field in ("time_s","observation","objects","intent","command"):
            bundle[name+"/"+field] = np.asarray([s[field] for s in trace],
                                               dtype=np.float64 if field=="time_s" else np.float32)
        with np.load(row["source"]) as physical:
            idx = np.searchsorted(physical["time"],bundle[name+"/time_s"])
            bundle[name+"/pose_after_tick"] = physical["pose"][idx]
            bundle[name+"/centers_after_tick"] = physical["object_centers"][idx]
        meta[name] = dict(method=model,condition=key,seed=row["seed"],intent_seed=row["intent_seed"],
                          passed=row["safe"],decisions=len(trace),time_s=row["time_s"])
    target = output/"wall_entry_01_reference_traces.npz"
    np.savez_compressed(target,**bundle)
    return dict(file=target.as_posix(),cases=meta)


def archive(output,result):
    history = result["screen"]["history"]["prev_four_b"]
    corrected = result["known_episodes"]["v36"]["prev_four_b"]
    examples = {"selected_125502":corrected,"original_history_125502":history}
    for key in ("long_wall","standard_exit","long_mover","cross","four_c","near_entry","far_entry"):
        examples["fresh_"+key] = result["fresh_episodes"]["v36"][key]
    # Keep one representative new standard four-wall failure if there is one.
    for key in ("four_a","four_b","four_c"):
        row = result["fresh_episodes"]["v36"][key]
        if not row["safe"]:
            examples["fresh_"+key] = row
            break
    replay = export_decisions(output/"wall_entry_01_replay.npz",examples,
        torch.load(result["checkpoint"],weights_only=True,map_location="cpu"),verification_case="selected_125502",
        extra_fields=("intent","intent_refresh","intent_target","passage_activity","motion_reliability",
                      "wall_retention_activity","wall_entry_permission","wall_entry_memory"))
    replay["verified_commands"] = replay.pop("verified_early_restart_commands")
    for key in examples:
        replay["cases"][key]["checkpoint"] = (str(Path(result["checkpoint"]).with_name("history.pt"))
                             if key=="original_history_125502" else result["checkpoint"])
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,(activity,progress) = plt.subplots(2,1,figsize=(7.7,5.2),layout="constrained")
    for row,label,color in ((history,"Single-frame motion estimate","#a9542d"),
                            (corrected,"Selected v36","#1c7283")):
        steps = [s for s in decisions(row) if s["time_s"]<=12.]
        t = [s["time_s"] for s in steps]
        activity.step(t,[s["wall_retention_activity"] for s in steps],where="post",label=label,color=color)
        with np.load(row["source"]) as raw:
            progress.plot(raw["time"]+.02,raw["pose"][:,0],color=color)
    activity.legend(fontsize=9)
    activity.set(title="Paired four-wall run, seed 125502",xlabel="Simulation time (s)",ylabel="Extra contraction",ylim=(-.05,1.08))
    progress.set(xlabel="Simulation time (s)",ylabel="Body center x (m)")
    progress.grid(axis="y",alpha=.25)
    figure = output/"wall_entry_01_timing.png"
    fig.savefig(figure,dpi=145)
    plt.close(fig)
    return dict(replay=replay,reference_traces=reference_traces(output,result),figure=figure.as_posix())
