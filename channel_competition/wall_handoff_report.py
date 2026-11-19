"""Archive native wall-pair trajectories, exact neural replays and closed-loop interventions."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from channel_competition.wall_handoff import DT, EVIDENCE, RUN, WEIGHT, archive, read, save_json
from channel_competition.wall_handoff_signals import trace_from

STAGES=("natural","geometry_controls","rear_boundary","first_detection","pathways","transfer","actions","reverse_actions","pivot","durations","state_exchange")


def summarize(group):
    return dict(total=len(group),two_walls_safe=sum(r["two_walls_safe"] is not None for r in group),
                region_safe=sum(r["safe"] for r in group),contact=sum(bool(r["contact"]) for r in group),
                boundary=sum(r["boundary"] for r in group),tilt=sum(r["tilt"] for r in group))


def episode_group(stage,k,c):
    if stage=="first_detection":
        return c["comparison"]
    if stage in ("geometry_controls","rear_boundary"):
        return c["geometry"]
    if stage=="natural":
        return f'{c["first"]}_{c["gap"]}'
    if stage=="pathways":
        return ("restored" if c["hide_prefix"] else "native")+"_"+c["probe"]
    if stage=="transfer":
        return f'{c["first"]}_{c["gap"]}_'+k.rsplit("_alignment_",1)[1]
    if stage=="durations":
        return "reverse_4s" if k.endswith("_4s") else "wall_center_1s"
    return f'{c["first"]}_{c["probe"]}'


def pivot_metrics(row,c,signal):
    tick=int(next(iter(signal["decisions"])))
    trace=trace_from(row["source"])
    recovery=[dict(seconds_after=round(s["time_s"]-tick*DT,2),alignment=s["goal_alignment"],command=s["command"])
              for s in trace if round(s["time_s"]/DT)-tick in (0,50,100,150)]
    with np.load(row["source"]) as a:
        t=a["time"]
        cmd=a["command"]
        pose=a["pose"]
        side=c["side"]
        gate_index=np.flatnonzero(pose[:,0]>=c["first"]-.4)[0]
        gate=t[gate_index]+DT
        until=min(gate+12.,row["two_walls_safe"] or row["time_s"])
        segment=(t>=gate)&(t<until)
        i=int(np.flatnonzero(np.rint(t/DT)==tick)[0])
        # Poses are post-step. Use the pose before the reverse decision and one second later.
        yaw=np.unwrap(pose[:,2])
        w2=np.flatnonzero(pose[:,0]>=c["first"]+c["gap"])
        return dict(gate_s=gate,window_end_s=until,first_reverse_s=float(t[i]),recovery=recovery,
                    reverse_s=float(DT*np.sum((cmd[:,0]<-.04)&segment)),
                    normalized_y_before_reverse_m=float(side*pose[i-1,1]),
                    turn_toward_inner_opening_rad=float(-side*(yaw[i+49]-yaw[i-1])),
                    mean_turn_command_toward_opening_rps=float(-side*cmd[i:i+50,1].mean()),
                    normalized_y_at_second_wall_m=None if not len(w2) else float(side*pose[w2[0],1]))


def initial_translation_pairs(rows):
    """Compare translated courses at the first received boxes and the next decision."""
    pairs={}
    for seed in (140101,140102,140103):
        for side in (1,-1):
            for suffix in ("","_measured"):
                names=[f"{seed}_{side}_{layout}{suffix}" for layout in ("near_goal_back","short_runup_rear_closer")]
                snapshots=[]
                for name in names:
                    result=rows[name]
                    with np.load(result["source"]) as a:
                        raw=a["obstacle_replay"]
                        first_box=raw[(raw[:,1]==0)&(raw[:,2]==0)][0]
                        receipt=np.flatnonzero(np.rint(a["time"]/DT)==first_box[0])[0]
                        next_decision=np.flatnonzero(np.rint(a["time"]/DT)==round(a["time"][0]/DT)+5)[0]
                        snapshots.append(dict(condition=name,safe=result["safe"],measured_xy=a["observed_pose"][0,:2].tolist(),
                            raw_box_xy=first_box[3:5].tolist(),first_wall_track_xy=a["track_centers"][receipt,0].tolist(),
                            box_receipt_s=float(a["time"][receipt]),initial_command=a["command"][0].tolist(),
                            next_decision_s=float(a["time"][next_decision]),next_command=a["command"][next_decision].tolist()))
                original,moved=snapshots
                shift=np.array([1.2,0.])
                pairs[names[1]]=dict(snapshots=snapshots,first_track_translation_error_m=float(np.linalg.norm(
                    np.array(moved["first_wall_track_xy"])-original["first_wall_track_xy"]-shift)),
                    raw_first_box_difference_m=float(np.linalg.norm(np.array(moved["raw_box_xy"])-original["raw_box_xy"])),
                    next_forward_difference_mps=abs(moved["next_command"][0]-original["next_command"][0]))
    return pairs


def pack_neural(signals,natural):
    old=archive("frozen_failure_study")["episodes"]
    packets={}
    for k,record in signals.items():
        if "_return_" in k:
            seed,restore=k.split("_return_")
            source=old[f"far_{seed}_hide_second_until_{restore}"]["source"]
        else:
            source=natural[k]["source"]
        stop=max(int(t) for t in record["decisions"])
        tr=[s for s in trace_from(source) if round(s["time_s"]/DT)<=stop]
        for field,tag in (("time_s","time"),("observation","ego"),("objects","boxes"),("command","command")):
            packets[k+"_"+tag]=np.array([s[field] for s in tr],dtype=np.float64 if tag=="time" else np.float32)
        labels=[s["evaluation_object_names"] for s in tr]
        packets[k+"_wall_slot"]=np.array([v.index("wall_2") if "wall_2" in v else -1 for v in labels],dtype=np.int8)
    for c in read(RUN/"pathways_plan.json").values():
        tag=f'prefix_{c["seed"]}_'+("restored" if c["hide_prefix"] else "native")
        if tag not in packets:
            with np.load(c["parent"]) as a:
                before=a["time"]<c["begin"]*DT
                packets[tag]=np.column_stack((a["time"][before],a["pose"][before],a["command"][before]))
    path=EVIDENCE/"wall_handoff_01_inputs.npz"
    np.savez_compressed(path,**packets)
    return path.as_posix()


def plot(rows,signals,translations,groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,((ax,bx),(cx,dx))=plt.subplots(2,2,figsize=(12.5,8.1),layout="constrained")
    hard="140101_1_3.7_1.8"
    easy="140101_1_2.5_1.8"
    swapped=hard+"_from_"+easy+"_0.0_4.0_both"
    for k,first,label,color in ((easy,2.5,"Short approach","#197567"),(hard,3.7,"Long approach","#ae5134"),
                                (swapped,3.7,"Long, 4 s action exchange","#40659b")):
        row=rows[k]
        with np.load(row["source"]) as a:
            t=a["time"]
            window=t<=((row["two_walls_safe"] or 16.)+.02)
            ax.plot(a["pose"][window,0]-first,a["pose"][window,1],color=color,label=label,lw=1.8)
    for x,y,hy in ((0,-.8,.75),(1.8,1.1,1.05)):
        ax.add_patch(Rectangle((x-.18,y-hy),.36,2*hy,facecolor=".78",edgecolor=".4",zorder=0))
    ax.set(xlim=(-1.3,2.75),ylim=(-1.8,2.4),aspect="equal",xlabel="Distance along course from wall 1 (m)",
           ylabel="Lateral position (m)",title="Tight spacing, seed 140101")
    ax.legend(fontsize=8,loc="lower left",frameon=True)
    modes=("full","hidden","body_drop","body_only","alignment_drop","steer_drop","brake_drop")
    labels=("Full view","Wall 2 hidden","Exclude from body field","Include only in body field",
            "Exchange forward alignment","Exchange steering projection","Exchange base inhibition")
    for i,seed in enumerate((130201,127702,130202)):
        snap=signals[f"{seed}_return_5.5"]["decisions"]["277"]
        bx.scatter([snap[k]["command"][0] for k in modes],np.arange(len(modes))+.12*(i-1),
                   s=22,label=str(seed),marker=("o","s","^")[i])
    bx.set(yticks=range(len(modes)),yticklabels=labels,xlabel="Forward command (m/s)",title="Same state at 5.54 s")
    bx.invert_yaxis()
    bx.axvline(0,c=".45",ls=":",lw=1)
    bx.grid(axis="x",alpha=.2)
    bx.legend(loc="lower right",fontsize=8)
    for i,suffix in enumerate(("legacy","measured")):
        pairs=[r for k,r in translations.items() if k.endswith("_measured")==(suffix=="measured")]
        err=[r["first_track_translation_error_m"] for r in pairs]
        jitter=np.linspace(-.06,.06,len(pairs))
        cx.scatter(i+jitter,err,color=("#ae5134","#197567")[i],s=32)
    cx.set(xticks=(0,1),xticklabels=("Historical registration","Timestamped registration"),
           ylabel="First wall track translation error (m)",xlim=(-.35,1.35),ylim=(-.06,1.36),
           title="Same course translated 1.2 m, six pairs")
    cx.grid(axis="y",alpha=.2)
    geometry=[("natural","2.5_1.8","Short approach"),("natural","3.7_1.8","Long approach"),
              ("geometry_controls","shorten_runup","Move start forward"),
              ("geometry_controls","near_goal_back","Short, move goal / front limit back"),
              ("rear_boundary","short_runup_rear_closer","Move start and rear limit forward"),
              ("rear_boundary","near_rear_farther","Short, move rear limit back")]
    y=np.arange(len(geometry))
    dx.barh(y-.18,[groups[s][k]["region_safe"] for s,k,_ in geometry],height=.32,color="#9dabae",label="Historical")
    dx.barh(y+.18,[groups["first_detection"][k]["region_safe"] for _,k,_ in geometry],height=.32,color="#197567",label="Timestamped")
    dx.set(yticks=y,yticklabels=[name for _,_,name in geometry],xticks=range(7),xlim=(0,6.25),
           xlabel="Safe full-course passages out of six",title="Frozen v37 at 1.8 m wall spacing")
    dx.invert_yaxis()
    dx.legend(loc="lower right",fontsize=8)
    path=EVIDENCE/"wall_handoff_01.png"
    fig.savefig(path,dpi=155)
    plt.close(fig)
    return path.as_posix()


def report():
    all_rows={}
    plans={}
    groups={}
    curves={}
    counts={}
    courses={}
    for stage in STAGES:
        rows=read(RUN/(stage+".json"))
        conditions=read(RUN/(stage+"_plan.json"))
        if rows.keys()!=conditions.keys() or set(rows)&set(all_rows):
            raise ValueError(f"Inconsistent set of episodes for {stage}")
        group=defaultdict(list)
        counts[stage]=len(rows)
        for k,r in rows.items():
            c=conditions[k]
            group[episode_group(stage,k,c)].append(r)
            course=f'{c["side"]}_{c["first"]}_{c["gap"]}'
            if "geometry" in c:
                course+="_"+c["geometry"]
            courses[course]=c["spec"]
            plans[k]=dict(stage=stage,course=course,**{n:v for n,v in c.items() if n not in ("spec","carry","stage","course")})
            with np.load(r["source"]) as a:
                idx=np.unique(np.r_[np.arange(0,len(a["time"]),5),len(a["time"])-1])
                curves[k]=np.column_stack((a["time"][idx],a["pose"][idx],a["command"][idx],
                                           a["true_twist"][idx])).astype(np.float32)
        groups[stage]={g:summarize(v) for g,v in group.items()}
        all_rows.update(rows)
    path=EVIDENCE/"wall_handoff_01_paths.npz"
    np.savez_compressed(path,**curves)
    signals=read(RUN/"signals.json")
    native=read(RUN/"natural.json")
    pivots={k:pivot_metrics(r,plans[k],signals[k]) for k,r in native.items() if k in signals}
    translations=initial_translation_pairs(all_rows)
    save_json(EVIDENCE/"wall_handoff_01.json",dict(checkpoint=WEIGHT.as_posix(),gradient_updates=0,
        physical_episodes=sum(counts.values()),counts=counts,groups=groups,courses=courses,conditions=plans,
        episodes=all_rows,same_state=signals,pivots=pivots,pivot_states=read(RUN/"pivot_states.json"),
        translation_pairs=translations,
        neural_inputs=pack_neural(signals,native),paths=path.as_posix(),figure=plot(all_rows,signals,translations,groups),
        path_columns=["command_time_s","post_step_x_m","post_step_y_m","post_step_yaw_rad",
                      "forward_mps","turn_radps","actual_forward_mps","actual_turn_radps"],
        design="Frozen deployment sampling on legged Go2, 110 s. Native conditions cross first-wall x, wall spacing "
               "and reflection with three fresh seeds; the final two walls shift with wall 2. Goal and map fixed "
               "in the factorial comparison. The geometry controls separately move the start or jointly move "
               "the goal and forward map limit along the course. Rear-boundary pairs change only the rear map limit "
               "against their matched baseline. The first-detection repeat uses the first measured position at "
               "its acquisition time to register the delayed reset-frame boxes. "
               "Two-wall passage is both tail gaps positive at once, without earlier contact, boundary or tilt. "
               "Same-state forks retain identical prior state, ego and intent draw. Body field is the body-sized "
               "local directional hazard field. The steering projection, forward alignment and base inhibition "
               "are distinct branches. Action exchanges replay the donor's executed command components at 20 ms; "
               "the other components, recurrent state and feedback follow the recipient. Reverse is a command "
               "below -0.04 m/s. Inner opening is the side of wall 2 facing the centerline. The original "
               "three restoration prefixes temporarily omitted wall 2; interventions in the native cohorts "
               "start from uninterrupted normal observations. Diagnostic labels identify the selected wall. "
               "The saved 10 Hz trajectories include the last physics step, not every command-verification tick."))


if __name__=="__main__":
    report()

