"""Summarize four-wall passage, matched trajectories, same-state interventions and spacing controls."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from channel_competition.rear_boundary_study import (
    DT, EVIDENCE, PREFIXES, REPORT, RUN, WEIGHT, cases, contexts, read, save_json)

STAGES = ("paths","timing","duration","spacing")


def summarize(rows):
    return dict(total=len(rows), four_walls=sum(r["safe"] for r in rows),
                two_walls=sum(r["two_walls_safe"] is not None for r in rows),
                contact=sum(bool(r["contact"]) for r in rows), boundary=sum(r["boundary"] for r in rows),
                tilt=sum(r["tilt"] for r in rows))


def encounter_motion(ticks, pose, cmd, first_wall, side, passage):
    """First reverse and sustained forward command while the robot is between the walls."""
    gate=np.flatnonzero(pose[:,0]>=first_wall-.4)
    if not len(gate):
        return None
    begin=ticks[gate[0]]+1
    end=min(begin+600,round(passage/DT) if passage is not None else ticks[-1]+1)
    use=(ticks>=begin)&(ticks<end)
    decision=(ticks-ticks[0])%5==0
    rev=np.flatnonzero(use & decision & (cmd[:,0]<-.04))
    result=dict(gate_s=float(begin*DT),reverse_s_in_encounter=float((use & (cmd[:,0]<-.04)).sum()*DT),
                first_reverse_s=None,forward_held_half_second_after_reverse_s=None,turn_to_opening_1s_rad=None)
    if not len(rev):
        return result
    i=rev[0]
    result["first_reverse_s"]=float(ticks[i]*DT)
    if i+49<len(ticks):
        yaw=np.unwrap(pose[i-1:i+50,2])
        result["turn_to_opening_1s_rad"]=float(-side*(yaw[-1]-yaw[0]))
    after=cmd[i:np.searchsorted(ticks,end),0]>.04
    if len(after)>=25:
        held=np.flatnonzero(np.convolve(after,np.ones(25,dtype=int),"valid")==25)
        if len(held):
            result["forward_held_half_second_after_reverse_s"]=float(held[0]*DT)
    return result


def plot(groups, signals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,((ax,bx),(cx,dx))=plt.subplots(2,2,figsize=(11.2,7.2),layout="constrained")
    labels=("A","B","C","D")
    keys=("native","whole_body","whole_other","before_body","reverse_body","after_body")
    counts=np.array([[groups[k][label]["four_walls"] for label in labels] for k in keys])
    ax.imshow(counts,vmin=0,vmax=6,cmap="Blues",aspect="auto")
    for (i,j),value in np.ndenumerate(counts):
        ax.text(j,i,f"{value}/6",ha="center",va="center",color="white" if value>=4 else "#15252d")
    ax.set(xticks=range(4),xticklabels=("A · near","B · far","C · far","D · near"),
           yticks=range(len(keys)),yticklabels=("Native","Body field throughout","Other paths throughout",
                                                 "Body field before reverse","Body field at reverse","Body field 1 s later"),
           title="Safe four-wall passages")
    labels=("Native","Body field","Other paths","Visibility change","Same visibility")
    variants=("native","body","other","visibility","continuous")
    for i,(names,color,label) in enumerate((("BC","#287c78","Far rear limit moved nearer"),
                                            ("AD","#9a563c","Near rear limit moved farther"))):
        rows=[r["reverse"] for k,r in signals.items() if k[-1] in names]
        for j,m in enumerate(variants):
            values=[r[m]["command"][0] for r in rows]
            x=j+(i-.5)*.23+np.linspace(-.043,.043,len(rows))
            bx.scatter(x,values,s=14,color=color,alpha=.7,label=label if j==0 else None)
    bx.axhline(0,ls=":",color=".4",lw=1)
    bx.set(xticks=range(5),xticklabels=labels,ylabel="Forward command (m/s)",title="Same state at the first reverse command")
    bx.tick_params(axis="x",labelrotation=20)
    bx.legend(fontsize=8)
    for target,keys,cols,names,maximum,title in (
            (cx,("native","approach_body","from_reverse_body","whole_body"),("C","D"),
             ("Native","Approach\nonly","From first\nreverse","Full run"),6,"Changing the duration of the signal"),
            (dx,("gap_1.8","gap_3.0"),("A","B"),("1.8 m","3.0 m"),4,"Native v37 on two new seeds and their mirrors")):
        xpos=np.arange(len(keys))
        for i,col in enumerate(cols):
            count=[groups[k][col]["four_walls"] for k in keys]
            near=col in ("A","D")
            bars=target.bar(xpos+(i-.5)*.36,count,width=.34,color="#9a563c" if near else "#287c78",
                            label=col+(" · near" if near else " · far"))
            target.bar_label(bars,padding=2,fontsize=8)
        target.set(xticks=xpos,xticklabels=names,ylim=(0,maximum+1.4),yticks=range(maximum+1),
                   ylabel="Safe four-wall passages",title=title)
        target.legend(loc="upper left",ncols=2,fontsize=8)
    path=EVIDENCE/"rear_boundary_01.png"
    fig.savefig(path,dpi=155)
    plt.close(fig)
    return path.as_posix()


def report():
    ctx=contexts()
    groups=defaultdict(lambda:defaultdict(list))
    episodes={}
    plans={}
    curves={}
    signals=read(RUN/"replay.json")
    stage_counts={}
    motion={}
    with np.load(PREFIXES) as pack:
        for k,c in ctx.items():
            groups["native"][c["layout"]].append(c["native"])
            a=pack[k+"_physics"]
            motion[k]=encounter_motion(a[:,0],a[:,1:4],a[:,4:],c["spec"]["objects"][0]["center"][0],
                                       c["side"],c["native"]["two_walls_safe"])
    for stage in STAGES:
        batch=read(RUN/(stage+".json"))
        jobs=cases(stage)
        if set(batch)!=set(jobs):
            raise ValueError(f"Incomplete {stage} batch")
        stage_counts[stage]=len(batch)
        for k,r in batch.items():
            c=jobs[k]
            if c["mode"]=="native":
                group=f'gap_{c["gap"]}'
                plans[k]=c
            else:
                group=c["window"]+"_"+c["mode"]
                plans[k]={f:c[f] for f in ("context","window","mode","begin","end","observed_rear_limit")}
            groups[group][c["layout"]].append(r)
            meta=read(Path(r["source"]).with_suffix(".json"))
            trace=read(meta["controller"]["trace"])
            decisions=np.rint(np.array([s["time_s"] for s in trace])/DT).astype(int)
            actual=np.diff([0]+[s["exchanges"] for s in trace])
            np.testing.assert_array_equal(actual,(decisions>=c["begin"]) & (decisions<c["end"]))
            r["exchanged_decisions"]=int(actual.sum())
            with np.load(r["source"]) as a:
                ticks=np.rint(a["time"]/DT).astype(int)
                command=a["command"]
                if c["mode"]!="native":
                    landmark={"whole":"start","approach":"start","from_reverse":"reverse"}.get(c["window"],c["window"])
                    first=int(np.searchsorted(ticks,c["begin"]))
                    predicted=signals[c["context"]][landmark][c["mode"]]["command"]
                    np.testing.assert_allclose(command[first],predicted,atol=1e-5,rtol=0)
                    r["first_intervention_command"]=command[first].tolist()
                if c["window"]=="reverse":
                    during=(ticks>=c["begin"]) & (ticks<c["end"])
                    after=(ticks>=c["end"]) & (ticks<c["end"]+150) & (command[:,0]<-.04)
                    r["reverse_during_pulse_s"]=float(np.sum(during & (command[:,0]<-.04))*DT)
                    r["first_reverse_within_3s_after_release_s"]=float((ticks[after][0]-c["end"])*DT) if after.any() else None
                motion[k]=encounter_motion(ticks,a["pose"],command,
                                           c["spec"]["objects"][0]["center"][0],c["side"],r["two_walls_safe"])
                ix=np.unique(np.r_[np.arange(0,len(a["time"]),5),len(a["time"])-1])
                curves[k]=np.column_stack((a["time"][ix],a["pose"][ix],a["command"][ix])).astype(np.float32)
            episodes[k]=r
    groups={g:{layout:summarize(v) for layout,v in members.items()} for g,members in groups.items()}
    traces=EVIDENCE/"rear_boundary_01_paths.npz"
    np.savez_compressed(traces,**curves)
    save_json(REPORT,dict(checkpoint=WEIGHT.as_posix(),gradient_updates=0,stage_counts=stage_counts,
        new_physical_episodes=sum(stage_counts.values()),reused_native_episodes=len(ctx),contexts=ctx,groups=groups,
        conditions=plans,episodes=episodes,encounter_motion=motion,same_state=signals,prefixes=PREFIXES.as_posix(),figure=plot(groups,signals),
        trajectories=traces.as_posix(),columns=["command_time_s","post_step_x_m","post_step_y_m","post_step_yaw_rad",
                                               "command_forward_mps","command_turn_radps"],
        design="All trials use timestamp-corrected first detection, frozen deployment intent sampling and 110 s. "
               "Only the observed rear limit in the selected network input changes; physical evaluation uses the real map. "
               "A/B and D/C are matched near/far rear limits; layouts share seeds and reflections. "
               "The reference pivot is the native first decision below -0.04 m/s after reaching 0.4 m before wall 1. "
               "The three one-second pulses run from -1, 0 and +1 s relative to this pivot. Whole runs start on the first decision. "
               "On C/D, two complementary duration windows cover the approach up to the native pivot or the rest of the run from it. "
               "Visibility swaps whole rays whose five-metre hit indicator changes; continuous swaps the remaining rays. "
               "Forward and yaw summaries at the pivot use the scheduled native pivot for each recipient. "
               "Seeds 141201 and 141202 with two reflections test native tight or wide spacing and the two rear limits."))


if __name__=="__main__":
    report()
