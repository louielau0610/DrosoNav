"""Archive closed-loop comparisons and paired reference states for the two learned decisions."""
from pathlib import Path

import numpy as np
import torch

from channel_competition.object_motion_report import export_decisions
from channel_competition.passage_recovery_learning import EVIDENCE,RUN,development,read
from channel_competition.passage_response_learning import decisions
from channel_competition.wall_retention_report import paired,summary
from common.experiment import save_json


def physics(row):
    return read(Path(row["source"]).with_suffix(".json"))


def plot(folder,selection,target):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,(wall,cross) = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    branches = read(folder/"branches.json")
    wall_rows = []
    for name,color in (("v36","#a45431"),("v35","#777a77")):
        row = next(r for r in branches if r["first"]==name and r["condition"]=="four_c")
        wall_rows.append((row["reference"],name,color,name=="v35"))
    selected = selection["episodes"]["last_four_c"]
    wall_rows.append((selected["source"],"v37","#167388",selected["safe"]))
    for path,label,color,safe in wall_rows:
        with np.load(path) as raw:
            wall.plot(raw["time"]+.02,raw["pose"][:,0],label=label,color=color,linewidth=1.6)
            wall.scatter(raw["time"][-1]+.02,raw["pose"][-1,0],marker="o" if safe else "x",s=23,color=color)
    late = next(r for r in branches if r["after"]=="v15" and r["station"]==13.)
    learned = next(r for r in read(folder/"learned_branches.json") if r["condition"]=="cross")
    for path,label,color in ((late["reference"],"v36","#a45431"),(late["source"],"v15","#777a77"),
                             (learned["source"],"v37","#167388")):
        with np.load(path) as raw:
            use = (raw["time"]>=31.64)&(raw["time"]<=35.04)
            cross.step(raw["time"][use],raw["command"][use,0],where="post",label=label,color=color,linewidth=1.5)
    cross.axvline(late["handoff_s"],color=".5",ls=":",linewidth=1)
    for ax in (wall,cross):
        ax.set_xlabel("Simulation time (s)")
        ax.grid(axis="y",alpha=.2)
        ax.legend()
    wall.set(title="Four walls, 127703",ylabel="Body center x (m)")
    cross.set(title="Crossing, identical prefix until 32.04 s",ylabel="Forward command (m/s)")
    fig.savefig(target,dpi=150)
    plt.close(fig)


def report(folder):
    torch.set_num_threads(1)
    output = EVIDENCE if folder.resolve()==RUN.resolve() else folder
    _,refs = development(folder)
    sel = read(folder/"selection.json")
    fresh = read(folder/"confirmation.json")
    family = {**read(folder/"confirm_mixed.json"),**read(folder/"confirm_static.json")}
    plan = read(folder/"freeze.json")
    known = {k:{m:summary({c:r for c,r in records.items() if c.startswith("dev_")==survey})
                for m,records in (("v36",refs),("v37",sel["episodes"]))}
             for k,survey in (("prior_54",False),("additional_six",True))}
    rates = {name:{m:summary({k:r[k] for k in keys}) for m,r in fresh.items()}
             for name,keys in (("streams",plan["streams"]),("paired_changes",list(plan["pairs"])))}
    failures = {k:dict(seed=r["seed"],contact=r["contact"],passages=physics(r)["true_object_passages"])
                for k,r in fresh["v37"].items() if not r["safe"]}
    replay_rows = {"rescued_four":sel["episodes"]["last_four_c"],"rescued_cross":sel["episodes"]["last_cross"]}
    for k in failures:
        replay_rows["fresh_"+k] = fresh["v37"][k]
        baseline = plan["pairs"].get(k)
        if baseline:
            replay_rows["fresh_"+baseline] = fresh["v37"][baseline]
    replay = export_decisions(output/"passage_recovery_01_replay.npz",replay_rows,
        torch.load(sel["checkpoint"],map_location="cpu",weights_only=True),verification_case="rescued_cross",
        extra_fields=("intent","intent_refresh","yield_memory","passage_activity","wall_retention_activity","wall_entry_permission"))
    replay["verified_crossing_commands"] = replay.pop("verified_early_restart_commands")
    direct = read(folder/"learned_branches.json")
    reference = next(r for r in read(folder/"branches.json") if r["after"]=="v15" and r["station"]==13.)
    matched_actions = {}
    for label,path in (("v36",reference["reference"]),("v15",reference["source"]),
                       ("v37",next(r["source"] for r in direct if r["condition"]=="cross"))):
        trace = decisions(dict(source=path))
        matched_actions[label] = [dict(time_s=s["time_s"],command=s["command"]) for s in trace
                                  if min(abs(s["time_s"]-t) for t in (32.04,32.54,33.04,33.54))<1e-6]
    zero = read(folder/"zero.json")["zero"]
    zero_panel = read(folder/"zero_panel.json")
    attribution = read(folder/"attribution.json")
    fit_effect = dict(known=summary(zero_panel["known"]),known_paired=paired(zero_panel["known"],sel["episodes"]),
                      fresh_paired=paired(zero_panel["fresh"],fresh["v37"]))
    for label,keys in (("streams",plan["streams"]),("paired_changes",plan["pairs"])):
        fit_effect[label] = summary({k:zero_panel["fresh"][k] for k in keys})
    screens = read(folder/"screen.json")
    isolation = {k:read(folder/(stage+".json")) for k,stage in (("carried_early","isolated_early"),
                 ("yield_only","isolated_yield"),("chosen_early","selected_early"))}
    counts = dict(prefixes=len(read(folder/"branches.json")),survey=sum(map(len,read(folder/"survey.json").values())),
        screening=sum(map(len,screens.values())),isolated=sum(len(rows) for d in isolation.values() for rows in d.values()),
        shortlist=sum(map(len,read(folder/"shortlist.json").values())),guards=sum(map(len,read(folder/"guards.json").values())),
        learned_prefixes=len(direct),zero=len(zero),additional_zero=zero_panel["additional"],
        attribution=sum(map(len,attribution.values())),
        frozen=sum(map(len,fresh.values())),family=sum(map(len,family.values())),
        restored=sum(len(rows) for f in folder.glob("restore_*.json") for rows in read(f).values()))
    figure = output/"passage_recovery_01_progress.png"
    plot(folder,sel,figure)
    teacher_rows = {m:{**{m:summary(r)},**{k:summary({c:v[c] for c in r}) for k,v in fresh.items()}}
                    for m,r in family.items()}
    save_json(output/"passage_recovery_01.json",dict(choice=sel["name"],checkpoint=sel["checkpoint"],
        known=known,all_known={"v36":summary(refs),"v37":sel["summary"]},known_paired=sel["compared"],
        fresh=rates,fresh_paired=paired(fresh["v36"],fresh["v37"]),family_comparison=teacher_rows,
        source_branches=read(folder/"branches.json"),learned_branches=direct,matched_actions=matched_actions,
        survey_plan=read(folder/"survey_plan.json"),
        survey=read(folder/"survey.json"),fit=read(folder/"fit.json"),zero=zero,zero_panel=zero_panel,fit_effect=fit_effect,
        isolation=isolation,screen=screens,attribution=attribution,
        selection_panel=sel["episodes"],fresh_episodes=fresh,freeze=plan,family_episodes=family,fresh_failures=failures,
        new_physical_sim_episodes=sum(counts.values()),episode_counts=counts,gradient_updates_per_selected_path=180,
        replay=replay,figure=figure.as_posix(),mppi_episodes=0))
