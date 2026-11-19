"""Archive paired safety, physical efficiency, interference and CPU measurements."""
from pathlib import Path
from statistics import median
import numpy as np

from channel_competition.frozen_comparison import (
    ARCHIVE,DEFAULT_RUN,MODELS,MOTION_CASES,PARAMETERS,ROOT,RUN,WALL_CASES,conditions,measurements,read,reference,save_json)

OUTPUT = (ROOT/"evidence" if RUN.resolve()==DEFAULT_RUN.resolve() else RUN)/"frozen_comparison_01.json"


def collected(stage):
    plan = read(RUN/(stage+"_plan.json"))
    result = {}
    for method,key in plan["pairs"]:
        result.setdefault(method,{})[key] = read(RUN/stage/method/key/"metrics.json")
    return result


def summary(rows,keys):
    selected = [rows[k] for k in keys]
    return dict(passed=sum(r["safe"] for r in selected),total=len(selected),
                contact=sum(bool(r["contact"]) for r in selected),boundary=sum(r["boundary"] for r in selected),
                tilt=sum(r["tilt"] for r in selected),timeout=sum(not r["safe"] and r["time_s"]==110. for r in selected),
                mean_penalized_time_s=sum(r["time_s"] if r["safe"] else 110. for r in selected)/len(selected))


def compare(rows,reference):
    both = {k:(r["time_s"]-reference[k]["time_s"]) for k,r in rows.items() if r["safe"] and reference[k]["safe"]}
    return dict(common=len(both),median_time_difference_s=median(both.values()) if both else None,
                faster=sum(v<0 for v in both.values()),slower=sum(v>0 for v in both.values()),
                gained=[k for k,r in rows.items() if r["safe"] and not reference[k]["safe"]],
                lost=[k for k,r in rows.items() if not r["safe"] and reference[k]["safe"]])


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = [("mppi","A* + dynamic MPPI","#185668"),("v37","v37","#ad542d"),
               ("speed08","Earlier network","#697c39"),("dwa","A* + DWA","#77618c")]
    keys = list(rows["v37"])
    fig,ax = plt.subplots(figsize=(9,5.6),layout="constrained")
    for i,(m,label,color) in enumerate(methods):
        y = np.arange(len(keys))+(i-1.5)*.15
        t = [rows[m][k]["time_s"] for k in keys]
        passed = np.array([rows[m][k]["safe"] for k in keys])
        ax.scatter(np.array(t)[passed],y[passed],s=25,c=color,label=label)
        ax.scatter(np.array(t)[~passed],y[~passed],marker="x",s=32,c=color)
    ax.set(yticks=np.arange(len(keys)),yticklabels=keys,xlabel="Elapsed simulation time (s)",title="Frozen 12-condition panel   |   filled: passed     cross: failed")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.09),ncol=4)
    path = OUTPUT.with_suffix(".png")
    fig.savefig(path,dpi=150)
    plt.close(fig)
    return path.as_posix()


def report():
    archive = read(ARCHIVE)
    panel = conditions(archive)
    freeze = archive["freeze"]
    keys = list(freeze["conditions"])
    groups = dict(all=keys,streams=freeze["streams"],paired_changes=list(freeze["pairs"]),
                  static=[k for k in keys if panel[k][0]["spec"]["family"]=="static"],
                  mixed=[k for k in keys if panel[k][0]["spec"]["family"]=="mixed"])
    rows = collected("baseline")
    for name in ("v37","zero"):
        rows[name] = {k:measurements(reference(archive,panel,name,k)) for k in keys}
    mechanisms = collected("mechanisms")
    mechanisms["v37"] = {k:(rows["v37"][k] if k in keys else measurements(reference(archive,panel,"v37",k)))
                         for k in WALL_CASES+MOTION_CASES}
    extra = collected("extension")
    budget = collected("budget")
    deadline = collected("deadline")
    neighbors = collected("wall_neighbors")
    timing = read(RUN/"timing.json")
    plan = dict(previous_round=ARCHIVE.as_posix(),conditions=freeze["conditions"],groups=groups,
                extension_conditions=read(RUN/"extension_plan.json")["conditions"],
                mechanism_conditions=read(RUN/"mechanisms_plan.json")["conditions"],
                wall_neighbors=read(RUN/"wall_neighbors_plan.json")["conditions"],
                checkpoints={k:v.as_posix() for k,v in MODELS.items()},planner=read(PARAMETERS),
                body_response="channel_competition/models/response.json",deadline_s=110.,
                sensing="Delayed anonymous boxes matched by time, object-axis heading, common Go2 body and aligned starts. Equal sensor seeds, trajectory-dependent observations. Controllers receive estimated pose/tracks and goal/bounds.",
                success="Clear entire obstacle region with no actual contact, map exit or tilt failure. Passage ends episode. Full nominal computation allowed; no injected action delay.",
                metrics="reentries count all tail-clear reversals, turns count yaw-command sign changes after discarding abs(w)<=0.1 rad/s. Low progress counts overlapping one-second windows with less than 6 cm signed axial gain; low displacement uses XY distance. Failures receive 110 s only in penalized mean.",
                mechanisms="early_off and early_carried each switch one v37 buffer. shared introduces the strongest concurrent motion background of another matched track bounded by its current motion reliability, without changing local approach history, gains or per-object action attribution. This is an interference intervention, not a retrained global architecture.")
    costs = {stage:sum(map(len,data.values())) for stage,data in
             (("baseline",collected("baseline")),("mechanisms",collected("mechanisms")),("wall_neighbors",neighbors),
              ("extension",extra),("budget",budget),("deadline",deadline))}
    costs["timing_capture"] = len(timing["results"])
    costs["restored"] = len(list((RUN/"restored").glob("*/*/metrics.json")))
    result = dict(protocol=plan,episodes=rows,summary={m:{g:summary(r,ks) for g,ks in groups.items()} for m,r in rows.items()},
                  versus_mppi={m:compare(r,rows["mppi"]) for m,r in rows.items() if m!="mppi"},
                  v36_archive={k:archive["fresh_episodes"]["v36"][k]["safe"] for k in keys},
                  mechanisms=mechanisms,wall_neighbors=neighbors,same_state_motion=read(RUN/"signals.json"),
                  extension=extra,timing=timing,budget=budget,deadline=deadline,
                  deadline_rule="On every 10 Hz decision, include measured simulated front end and adapter. If elapsed time exceeds the common deadline, hold last applied action and supply that action as previous command on the next decision. Internal policy state advances. Execution is not preempted; 20 ms simulator does not inject sub-tick delay. Timing noise can change closed-loop results.",
                  new_episode_counts=costs,new_physical_sim_episodes=sum(costs.values()),updates=0,figure=figure(rows))
    save_json(OUTPUT,result)
    print("Archived",result["new_physical_sim_episodes"],"new Go2 episodes.")


if __name__=="__main__":
    report()

