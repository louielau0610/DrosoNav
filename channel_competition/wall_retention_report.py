"""Archive closed-loop outcomes, compute cost and limits of the short-horizon training round."""
from statistics import median
from pathlib import Path

import numpy as np

from channel_competition.object_motion_report import pair_paths
from channel_competition.passage_response_learning import decisions
from channel_competition.wall_retention_learning import EVIDENCE, RUN, SOURCE, known, read
from common.experiment import save_json


def summary(rows):
    return dict(passed=sum(r["safe"] for r in rows.values()), total=len(rows),
        collisions=sum(r["collision"] for r in rows.values()),failed=[k for k,r in rows.items() if not r["safe"]])


def paired(parent, candidate):
    common = [k for k in candidate if candidate[k]["safe"] and parent[k]["safe"]]
    difference = [candidate[k]["time_s"]-parent[k]["time_s"] for k in common]
    return dict(rescued=[k for k in candidate if candidate[k]["safe"] and not parent[k]["safe"]],
        lost=[k for k in candidate if parent[k]["safe"] and not candidate[k]["safe"]],
        paired_safe=len(common), median_time_change_s=median(difference) if difference else None,
        over_5s_slower={k:round(candidate[k]["time_s"]-parent[k]["time_s"],2) for k in common
                        if candidate[k]["time_s"]-parent[k]["time_s"]>5.})


def plot_first_wall(base, candidate, target):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Polygon

    fig, (track, progress) = plt.subplots(2,1,figsize=(7.6,5.4),layout="constrained")
    for obj in read(Path(candidate["source"]).with_suffix(".json"))["spec"]["objects"]:
        x, y = obj["half_size"]
        angle = obj.get("yaw",0.)
        c, s = np.cos(angle), np.sin(angle)
        corners = np.array([[-x,-y],[x,-y],[x,y],[-x,y]]) @ np.array([[c,s],[-s,c]])
        track.add_patch(Polygon(corners+obj["center"],facecolor=".80"))
    for row,label,color in ((base,"v34","#a3512d"),(candidate,"v35","#226f86")):
        with np.load(row["source"]) as recording:
            x,y = recording["pose"][:,:2].T
            track.plot(x,y,color=color,linewidth=1.6,label=label)
            track.plot(x[-1],y[-1],"o",color=color,markersize=4)
            progress.plot(recording["time"]+.02,x,color=color,label=label)
    track.set(xlabel="Course x (m)",ylabel="Course y (m)",title="Four-wall course, seed 123505")
    track.set_aspect("equal",adjustable="datalim")
    track.legend()
    progress.set(xlabel="Simulation time (s)",ylabel="Body center x (m)")
    progress.grid(axis="y",alpha=.2)
    fig.savefig(target,dpi=145)
    plt.close(fig)


def report(folder):
    output = EVIDENCE if folder.resolve()==RUN.resolve() else folder
    old = read(SOURCE)
    _, parent = known(old)
    selection = read(folder/"selection.json")
    panel = {"v34":parent, **selection["comparison"]}
    fresh = read(folder/"confirmation.json")
    groups = {"six_streams":("four_a","four_b","eight","cross","restart","long_wall"),
              "shape_changes":("long_mover","short_wall")}
    selected = selection["candidate"]
    audit = {}
    for group, keys in groups.items():
        subset = {m:{k:rows[k] for k in keys} for m,rows in fresh.items()}
        audit[group] = dict(methods={m:summary(rows) for m,rows in subset.items()},
            paired={m:paired(subset["v34"],rows) for m,rows in subset.items() if m!="v34"})
    early = read(folder/"early.json")
    initial = read(folder/"initial.json")["initial"]
    diagnostic = read(folder/"diagnosis.json") if (folder/"diagnosis.json").exists() else []
    counts = dict(early=len(early), zero_update=len(initial), known=sum(len(v) for k,v in panel.items() if k!="v34"),
        confirmation=sum(len(v) for v in fresh.values()),post_confirmation_diagnosis=len(diagnostic))
    # Regeneration is necessary only if the optional raw parent files were unavailable.
    parents = sum(len(rows) for f in folder.glob("parent_*.json") for rows in read(f).values())
    counts["rebuilt_parent"] = parents
    hold = {g:details["paired"][selected]["lost"] for g,details in audit.items()}
    first_wall = {}
    for key in ("four_a","four_b","short_wall"):
        row = fresh[selected][key]
        steps = decisions(row)
        gate = np.asarray([s["wall_retention_activity"] for s in steps if s["time_s"]<9.])
        passages = read(Path(row["source"]).with_suffix(".json"))["true_object_passages"]
        first_wall[key] = dict(first_9s_mean_activity=float(gate.mean()),
            first_9s_fraction_over_point99=float((gate>.99).mean()),wall_1=passages["wall_1"])
    checks = {}
    for group, rows, keys in (("known",panel,("fresh_four_walls","new_phase_right","fresh_longer_wall_left")),
                              ("confirmation",fresh,("four_a","short_wall","cross","long_mover","long_wall"))):
        for k in keys:
            acted, base = rows[selected][k],rows["v34"][k]
            if all(Path(r["source"]).is_file() for r in (acted,base)):
                checks[group+"/"+k] = pair_paths(acted,base)
    result = dict(selection=selected,checkpoint=selection["checkpoint"],known_eligible=selection["eligible"],
        regressions_on_confirmation=hold, known={m:summary(rows) for m,rows in panel.items()},
        known_paired={k:paired(parent,v) for k,v in panel.items() if k!="v34"},fresh=audit,
        early=early,zero_update=initial,post_confirmation_diagnosis=diagnostic,
        fit=read(folder/"fit.json"),conditions=read(folder/"frozen_plan.json"),
        selection_rule=selection["rule"],episode_counts=counts,new_physical_sim_episodes=sum(counts.values()),
        training_data=(EVIDENCE/"wall_retention_01_demos.npz").as_posix(),known_episodes=panel,
        fresh_episodes=fresh,paired_paths=checks,first_wall=first_wall,
        supermimic_paper="https://arxiv.org/abs/2610.28480",
        supermimic_code="https://github.com/HybridRobotics/supermimic", mppi_episodes=0)
    if Path(parent["fresh_four_walls"]["source"]).is_file():
        figure = output/"wall_retention_01_first_wall.png"
        plot_first_wall(parent["fresh_four_walls"],panel[selected]["fresh_four_walls"],figure)
        result["first_wall_figure"] = figure.as_posix()
    save_json(output/"wall_retention_01.json",result)
