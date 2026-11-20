"""Summarize release policies, including events never reached under sustained input."""
from collections import defaultdict

import numpy as np

from channel_competition.handoff_release import (
    DT, EVIDENCE, EVENTS, PREFIXES, REPORT, RUN, WEIGHT, parents, read, release_plan, save_json)
from common.go2.completion import obstacle_tail_clearances


def summary(rows):
    fired=[r for r in rows if r["released"]]
    delays=[r["delay_s"] for r in fired]
    return dict(total=len(rows),released=len(fired),safe=sum(r["safe"] for r in rows),
                two_walls=sum(r["two_walls"] for r in rows),safe_released=sum(r["safe"] for r in fired),
                lost_vs_hold=sum(r["hold_safe"] and not r["safe"] for r in rows),
                rescued_vs_hold=sum(not r["hold_safe"] and r["safe"] for r in rows),
                contacts=sum(r["contact"] for r in rows),boundary=sum(r["boundary"] for r in rows),
                tilt=sum(r["tilt"] for r in rows),
                delay_range_s=[min(delays),max(delays)] if delays else None)


def plot(groups, cases, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(14.1,4.4),width_ratios=(1.05,1.1,.55),layout="constrained")
    events=("native","hold",*EVENTS,"both_walls")
    layouts=("C","B","D")
    ratios=np.array([[groups[e][l]["safe"]/groups[e][l]["total"] for l in layouts] for e in events])
    ax.imshow(ratios,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    for (i,j),ratio in np.ndenumerate(ratios):
        g=groups[events[i]][layouts[j]]
        ax.text(j,i,f'{g["safe"]}/{g["total"]}',ha="center",va="center",color="white" if ratio>.55 else "#18242c")
    ax.set(yticks=range(len(events)),yticklabels=("Native","Sustained","Forward for 0.5 s","Pointing into opening",
                                                   "Body clears wall 1","Body clears both walls"),
           xticks=range(3),xticklabels=("Development C","New seeds B","Reverse test D"),title="Safe four-wall passages")
    keys=[k for layout in ("C","B") for k,c in cases.items() if c["layout"]==layout]
    colors=("#2b6384","#bf8227","#764c83")
    for i,k in enumerate(keys):
        for j,e in enumerate(EVENTS):
            r=results[k][e]
            if r["released"]:
                bx.scatter(r["delay_s"],i+(j-1)*.17,s=27,marker=("o","^","s")[j],
                           facecolors=colors[j] if r["safe"] else "white",edgecolors=colors[j])
    bx.set(yticks=range(len(keys)),yticklabels=[k.replace("_"," / ") for k in keys],xlabel="Seconds of intervention",
           title="Release time and full-course outcome")
    bx.invert_yaxis()
    handles=[plt.Line2D([],[],ls="",marker=m,color=c,label=lab) for m,c,lab in
             zip(("o","^","s"),colors,("Forward","Opening","Tail"),strict=True)]
    bx.legend(handles=handles,fontsize=8,title="Filled = safe",title_fontsize=8)
    nearby=np.array([[int(results[k][e]["safe"]) for e in ("opening_early","opening","opening_late")] for k in keys])
    cx.imshow(nearby,aspect="auto",cmap="Blues",vmin=0,vmax=1,interpolation="nearest")
    bx.set_ylim(len(keys)-.5,-.5)
    for (i,j),passed in np.ndenumerate(nearby):
        cx.text(j,i,"✓" if passed else "×",ha="center",va="center",color="white" if passed else "#555")
    cx.set(yticks=[],xticks=(0,1,2),xticklabels=("−0.1","0","+0.1"),xlabel="Shift from opening event (s)",
           title="Safe after release")
    path=EVIDENCE/"handoff_release_01.png"
    fig.savefig(path,dpi=150)
    plt.close(fig)
    return path.as_posix()


def report():
    cases=parents()
    schedule=release_plan(cases)
    for k,extra in release_plan(cases,neighbors=True).items():
        schedule[k].update(extra)
    branches={**read(RUN/"branches.json"),**read(RUN/"neighbors.json")}
    unique={f"{key}_at_{end}" for key,events in schedule.items() for end in events.values() if end is not None}
    if unique!=branches.keys():
        raise ValueError("Incomplete set of release runs")
    by_group=defaultdict(lambda:defaultdict(list))
    results={}
    curves={}
    for k,c in cases.items():
        results[k]={}
        for control,r in (("native",c["native"]),("hold",c["hold"])):
            results[k][control]=dict(released=False,delay_s=None,safe=r["safe"],two_walls=r["two_walls_safe"] is not None,
                hold_safe=c["hold"]["safe"],time_s=r["time_s"],contact=bool(r["contact"]),boundary=r["boundary"],tilt=r["tilt"])
            by_group[control][c["layout"]].append(results[k][control])
        wall=c["spec"]["objects"][0]
        for event,end in schedule[k].items():
            name=f"{k}_at_{end}" if end is not None else None
            r=branches[name] if name is not None else c["hold"]
            entry=dict(episode=name,released=name is not None,delay_s=(end-c["reverse"])*DT if end is not None else None,
                       hold_safe=c["hold"]["safe"],safe=r["safe"],time_s=r["time_s"],two_walls=r["two_walls_safe"] is not None,
                       two_walls_safe_s=r["two_walls_safe"],contact=bool(r["contact"]),boundary=r["boundary"],tilt=r["tilt"])
            if name is not None and name not in curves:
                with np.load(r["source"]) as a:
                    ticks=np.rint(a["time"]/DT).astype(int)
                    pose=a["pose"]
                    i=int(np.searchsorted(ticks,end))
                    gaps=obstacle_tail_clearances(pose[i-1:],c["spec"]["start"],c["spec"]["goal"],
                        np.array([wall["center"]]),np.array([wall["half_size"]]),np.array([wall.get("yaw",0.)]))[:,0]
                    r["wall1_tail_gap_at_release_m"]=float(gaps[0])
                    r["wall1_reentries_after_release"]=int(np.count_nonzero(np.diff((gaps>0).astype(int))<0))
                    r["post_release_motion"]={}
                    for seconds in (1,2):
                        stop=i+round(seconds/DT)
                        if stop<=len(ticks):
                            delta=pose[stop-1,:2]-pose[i-1,:2]
                            yaw=np.unwrap(pose[i-1:stop,2])
                            r["post_release_motion"][str(seconds)]=dict(forward_progress_m=float(delta[0]),
                                lateral_toward_inner_side_m=float(-c["side"]*delta[1]),
                                turn_toward_inner_side_rad=float(-c["side"]*(yaw[-1]-yaw[0])),
                                reverse_command_s=float(np.count_nonzero(a["command"][i:stop,0]<-.04)*DT))
                    meta=read(r["source"][:-4]+".json")
                    trace=read(meta["controller"]["trace"])
                    at=np.rint(np.array([s["time_s"] for s in trace])/DT).astype(int)
                    switches=np.diff([0]+[s["exchanges"] for s in trace])
                    np.testing.assert_array_equal(switches,(at>=c["reverse"]) & (at<end))
                    keep=np.unique(np.r_[np.arange(0,len(ticks),5),i,len(ticks)-1])
                    curves[name]=np.column_stack((a["time"][keep],pose[keep],a["command"][keep])).astype(np.float32)
            results[k][event]=entry
            by_group[event][c["layout"]].append(entry)
    groups={e:{l:summary(v) for l,v in ls.items()} for e,ls in by_group.items()}
    clock={}
    for layout in ("C","D","B"):
        for event in ("opening","tail"):
            pairs=[(results[k][event],results[k]["mirror_"+event]) for k,c in cases.items()
                   if c["layout"]==layout and "mirror_"+event in results[k]]
            clock[layout+"_"+event]=dict(n=len(pairs),own_safe=sum(a["safe"] for a,b in pairs),
                matched_delay_safe=sum(b["safe"] for a,b in pairs),own_only=sum(a["safe"] and not b["safe"] for a,b in pairs),
                matched_only=sum(b["safe"] and not a["safe"] for a,b in pairs),
                same_time=sum(a["delay_s"]==b["delay_s"] for a,b in pairs))
    nearby={}
    for layout in ("C","B"):
        triples=[tuple(results[k][e]["safe"] for e in ("opening_early","opening","opening_late"))
                 for k,c in cases.items() if c["layout"]==layout and "opening_early" in results[k]]
        nearby[layout]=dict(total=len(triples),all_three_safe=sum(all(t) for t in triples),
                            mixed=sum(any(t) and not all(t) for t in triples),all_failed=sum(not any(t) for t in triples))
    paths=EVIDENCE/"handoff_release_01_paths.npz"
    np.savez_compressed(paths,**curves)
    fresh=sum(c["layout"]=="B" for c in cases.values())
    save_json(REPORT,dict(checkpoint=WEIGHT.as_posix(),gradient_updates=0,new_native_and_sustained=2*fresh,
        reused_native_and_sustained=2*(len(cases)-fresh),unique_new_release_episodes=len(branches),
        new_physical_episodes=2*fresh+len(branches),parents=cases,groups=groups,paired_timing=clock,opening_neighbors=nearby,events=results,
        branches=branches,figure=plot(groups,cases,results),prefixes=PREFIXES.as_posix(),paths=paths.as_posix(),
        prefix_columns=["command_tick","post_step_x","post_step_y","post_step_yaw","forward","turn"],
        sample_columns=["decision_tick","preceding_measured_forward","forward_held_half_second","opening_margin_m","wall1_tail_gap_m"],
        path_columns=["command_time_s","post_step_x","post_step_y","post_step_yaw","forward","turn"],
        design="All starts use timestamp-corrected localization. At the native first reverse the body field receives the partner rear limit. "
               "The first qualifying 10 Hz decision returns to the real input permanently. Speed uses the preceding 25 odometry samples above "
               "0.04 m/s after intervention start. Opening requires a forward heading whose straight passage band clears the inner edge of wall 2 "
               "and the opposite side boundary at both wall faces, including body width. Tail uses the prior pose and signed whole-body clearance. "
               "The late control releases on the first decision after safe clearance of both walls. Geometry is diagnostic truth. "
               "No event retains the sustained trajectory and is counted in the outcome denominator. Mirror-clock comparisons require both events. "
               "Exact common prefixes are checked every 20 ms. The small cohorts are not independent replications across every intervention."))


if __name__=="__main__":
    report()
