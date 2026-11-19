"""Archive the paired v37 speed, missing-detection, memory and action interventions."""
from pathlib import Path

import numpy as np

from channel_competition.encounter_visibility import (
    DT, EVIDENCE, RUN, SEEDS, SPEEDS, SWITCH_AFTER, TARGET, WEIGHT, compare_prefix, read, save_json)

STAGES = ("native", "gaps", "mechanisms", "action_swaps", "split_history", "recovery_swaps", "motor_components")


def tally(rows):
    return dict(passed=sum(bool(r["safe"]) for r in rows), total=len(rows),
                target_contacts=sum(any(TARGET in e["pair"] for e in r["contact"]) for r in rows),
                safe_actor_first=sum(r["safe"] and r["order"]=="actor_first" for r in rows),
                safe_robot_first=sum(r["safe"] and r["order"]=="robot_first" for r in rows))


def protocol_groups(rows):
    groups={}
    def add(name,keys):
        groups[name]=tally([rows[k] for k in keys])
    for phase in ("matched","edge"):
        for speed in SPEEDS:
            add(f"{phase}_{speed}",[f"{s}_{phase}_{speed}" for s in SEEDS])
    for suffix in ("during","during_no_velocity","during_no_history","during_both",
                   "during_no_approach","during_no_background","visible_reset"):
        add(suffix,[f"{s}_edge_{v}_{suffix}" for s in SEEDS for v in SPEEDS])
    for suffix in ("short","startup"):
        add(suffix,[f"{s}_edge_steady_{suffix}" for s in SEEDS])
    for speed in ("slow","fast"):
        add("steady_commands_"+speed,[f"{s}_matched_{speed}_steady_commands" for s in SEEDS])
    for suffix in ("swapped","during_swapped","swapped_after_return","during_swapped_after_return",
                   "swapped_after_return_forward","swapped_after_return_turn"):
        add(suffix,[f"{s}_edge_slow_{suffix}" for s in SEEDS])
    return groups


def returns(row):
    detail=read(Path(row["source"]).with_suffix(".json"))
    trace=read(detail["controller"]["trace"])
    def target_boxes(step):
        boxes=[]
        for j,name in enumerate(step["evaluation_object_names"]):
            if name!=TARGET:
                continue
            box=step["objects"][j]
            boxes.append(dict(key=step["object_identities"][j],age_s=2*box[5],
                              speed_mps=float(1.2*np.linalg.norm(box[2:4]))))
        return boxes
    restored=row["gap"]["restored_tick"]
    first=next(s for s in trace if round(s["time_s"]/DT)>=restored)
    return dict(first_decision_s=first["time_s"], reported_tracks=target_boxes(first),command=first["command"])


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(crossing,actions)=plt.subplots(1,2,figsize=(10.6,4),layout="constrained")
    x=list(SPEEDS.values())
    for seed in SEEDS:
        t=[rows[f"{seed}_matched_{speed}"]["robot_crossing"][0] for speed in SPEEDS]
        crossing.plot(x,t,"o-",c="#186675",alpha=.8,ms=4)
        t=[rows[f"{seed}_matched_{speed}_steady_commands"]["robot_crossing"][0] for speed in ("slow","fast")]
        crossing.plot(x[::2],t,":",c="#98502d",lw=1.4)
    crossing.plot([],[],c="#186675",marker="o",label="Frozen v37")
    crossing.plot([],[],":",c="#98502d",label="Replay steady-speed commands")
    crossing.set(xlabel="Target outbound speed after 21.0 s (m/s)",ylabel="Robot center crossing time (s)",
                 title="20.1 s release / four paired seeds",xticks=x)
    crossing.legend(frameon=False)
    seed=136102
    for label,key,color in (("Full detections","", "#a04436"),("Eight target frames missing","_during","#186675")):
        with np.load(rows[f"{seed}_edge_slow"+key]["source"]) as a:
            keep=(a["time"]>=21.9)&(a["time"]<=24.1)
            actions.step(a["time"][keep],a["command"][keep,0],where="post",label=label,c=color)
    actions.axvspan(22.14,22.94,color=".5",alpha=.12)
    actions.axvspan(22.94,23.74,color="#dda443",alpha=.23)
    for t,label in ((22.54,"Missing detections"),(23.34,"After reacquisition")):
        actions.text(t,.99,label,transform=actions.get_xaxis_transform(),ha="center",va="top",fontsize=8)
    actions.set(xlabel="Simulation time (s)",ylabel="Forward command (m/s)",
                title="21.3 s release / slowing target / seed 136102",ylim=(-.2,1.02))
    actions.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.15),ncol=2,fontsize=8)
    for ax in (crossing,actions):
        ax.grid(axis="y",alpha=.2)
    out=EVIDENCE/"encounter_visibility_01.png"
    fig.savefig(out,dpi=155)
    plt.close(fig)
    return out.as_posix()


def archive():
    rows,plans,counts={},{},{}
    native_keys=set(read(RUN/"native_plan.json"))
    for stage in STAGES:
        entries=read(RUN/(stage+".json"))
        counts[stage]=len(entries)
        rows.update(entries)
        plans.update(read(RUN/(stage+"_plan.json")))
    courses={}
    conditions={}
    paths={}
    for name,row in rows.items():
        case=plans[name]
        layout="original" if case["seed"]<136300 else "mirror"
        course=f"{layout}_{case['phase']}_{case['speed']}"
        courses[course]=case["spec"]
        conditions[name]=dict(course=course,**{k:v for k,v in case.items() if k!="spec"})
        if case["speed"]!=SPEEDS["steady"] and name in native_keys:
            steady=rows[name.rsplit("_",1)[0]+"_steady"]
            row["switch_prefix"]=compare_prefix(row,steady,case["onset"]+SWITCH_AFTER)
        if name.endswith(("_during","_startup","_short")):
            row["after_detections_return"]=returns(row)
        with np.load(row["source"]) as a:
            t=a["time"]
            keep=t>=case["onset"]-.4
            detail=read(Path(row["source"]).with_suffix(".json"))
            target_index=detail["object_names"].index(TARGET)
            paths[name]=np.column_stack((t[keep],a["pose"][keep,:3],a["object_centers"][keep,target_index],
                                         a["command"][keep])).astype(np.float32)
    packet=EVIDENCE/"encounter_visibility_01_paths.npz"
    np.savez_compressed(packet,**paths)
    speed_effect={}
    first_decision={}
    for seed in SEEDS:
        # First manipulated decision precedes the speed change; one row per seed is sufficient.
        first_decision[seed]={suffix:rows[f"{seed}_edge_steady_{suffix}"]["target_samples"][0]
                              for suffix in ("during","during_no_velocity","during_no_approach","during_no_background")}
        for speed in ("slow","fast"):
            name=f"{seed}_matched_{speed}"
            native=rows[name]
            replay=rows[name+"_steady_commands"]
            speed_effect[name]=dict(crossing_time_change_vs_steady_s=native["robot_crossing"][0]-
                                    rows[f"{seed}_matched_steady"]["robot_crossing"][0],
                                    completion_change_vs_replay_s=native["time_s"]-replay["time_s"])
    save_json(EVIDENCE/"encounter_visibility_01.json",dict(
        weights=WEIGHT.as_posix(),gradient_updates=0,physical_episodes=sum(counts.values()),counts=counts,
        seeds=SEEDS,courses=courses,conditions=conditions,groups=protocol_groups(rows),speed_effect=speed_effect,
        first_gap_decision=first_decision,
        episodes=rows,paths=packet.as_posix(),figure=figure(rows),
        path_columns=["command_time_s","post_step_x_m","post_step_y_m","post_step_yaw_rad",
                      "post_step_target_x_m","post_step_target_y_m","forward_command_mps","yaw_command_radps"],
        protocol="Go2 physics / deployment intent seed = episode seed + 100. Actual target contacts, other contacts, "
                 "boundary and tilt are part of whole-region passage. Outbound center order is diagnostic. "
                 "20.1 and 21.3 s are fixed release times taken from earlier development. Speed may change 0.9 s later. "
                 "Drop only the target's simulated returns by acquisition tick, upstream of anonymous association. "
                 "Velocity masking removes measured velocity from all consumers, including center extrapolation. "
                 "Reset approach to 0 or background to 1 for the target key before each of eight decisions. "
                 "Action exchanges use the donor's executed commands, with both networks frozen. "
                 "Window endpoints are exclusive, expressed in 20 ms physics ticks. All missing-input and command "
                 "interventions have matched pre-intervention motion and commands. Files contain the seeds, "
                 "course geometry, detection windows, applied anonymous keys and command donors."))


if __name__=="__main__":
    archive()

