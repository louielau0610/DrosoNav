"""Build the failure inventory and paired physical evidence for frozen v37."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from common.go2.geometry import FOOTPRINT
from channel_competition.frozen_failure_study import (
    DT, EVIDENCE, RUN, SEEDS, WEIGHT, archive, bio_simulation, compare_prefix, metrics, read, save_json)

STAGES=("survey","matched_controls","branches","controls","legacy_interactions","matched_gaps","matched_resets",
        "entry_geometry","wall_inputs","wall_return")


def score(row):
    if row["safe"]:
        return "pass"
    if row["contact"]:
        return "contact"
    if row["boundary"]:
        return "boundary"
    if row["tilt"]:
        return "tilt"
    return "timeout"


def summarize(rows):
    counts=Counter(score(r) for r in rows)
    return dict(total=len(rows),passed=counts["pass"],outcomes=dict(counts),
                any_boundary=sum(bool(r["boundary"]) for r in rows),any_tilt=sum(bool(r["tilt"]) for r in rows),
                warning_on_pass=sum(bool(r["safe"] and r["clearance_warning"]) for r in rows))


def exit_space(spec):
    course=bio_simulation.DynamicCourse(spec)
    direction=course.goal[:2]-course.start[:2]
    direction=direction/np.linalg.norm(direction)
    xmin,xmax,ymin,ymax=course.limits
    largest=max(np.dot([x,y],direction) for x in (xmin,xmax) for y in (ymin,ymax))
    centers=course.object_centers(0.)
    faces=[]
    for obj,center in zip(course.objects,centers):
        c,s=np.cos(obj["yaw"]),np.sin(obj["yaw"])
        hx,hy=obj["half_size"]
        extent=hx*abs(np.dot(direction,[c,s]))+hy*abs(np.dot(direction,[-s,c]))
        faces.append(float(center@direction+extent))
    room=float(largest-max(faces))
    return dict(exit_object=course.objects[int(np.argmax(faces))]["name"],room_m=room,
                minimum_possible_projected_body_length_m=float(2*min(FOOTPRINT)),
                impossible_under_current_score=bool(room<=2*min(FOOTPRINT)))


def project_crossing(center,vel,body_speed,half_sizes,angle):
    x,y=center
    c,s=abs(np.cos(angle)),abs(np.sin(angle))
    hx,hy=half_sizes
    sx=FOOTPRINT[0]+hx*c+hy*s
    sy=FOOTPRINT[1]+hx*s+hy*c
    separation=abs(y)-sy
    lateral_closing=-np.sign(y)*vel[1]
    longitudinal_closing=body_speed-vel[0]
    t_entry=0. if separation<=0. else float(separation/lateral_closing) if lateral_closing>0 else None
    t_clear=0. if x+sx<=0. else float((x+sx)/longitudinal_closing) if longitudinal_closing>0 else None
    reserve=None if t_entry is None or t_clear is None else t_entry-t_clear
    return dict(status="projected" if reserve is not None else "no_finite_crossing",
                actor_entry_s=t_entry,tail_clear_s=t_clear,reserve_s=reserve)


def crossing_snapshot(step):
    names=step["evaluation_object_names"]
    indexes=[j for j,n in enumerate(names) if n=="restart_3"]
    if not indexes:
        return dict(t=step["time_s"],status="out_of_view")
    j=min(indexes,key=lambda i:step["objects"][i][5])
    box=np.asarray(step["objects"][j])
    vel=1.2*box[2:4]
    relative=4*box[:2]+2*box[5]*vel
    angle=.5*np.arctan2(box[10],box[11])
    return dict(t=step["time_s"],**project_crossing(relative,vel,.75*step["observation"][4],box[8:10],angle),
                key=step["object_identities"][j],slots_for_target=len(indexes),age_s=float(2*box[5]),
                target_speed_mps=float(np.linalg.norm(vel)),forward_cmd=step["command"][0],
                passage_activity=step["passage_activity"][j],approach=step["object_approach"][j])


def crossing_analysis(rows,conditions):
    values={}
    confusion=defaultdict(Counter)
    for k,r in rows.items():
        c=conditions[k]
        if c["group"] not in ("new_crossing","center_control"):
            continue
        raw=read(Path(r["source"]).with_suffix(".json"))
        trace=read(raw["controller"]["trace"])
        actual=r["crossing"]
        label=("safe_"+actual["order"]) if r["safe"] else score(r)
        snapshots={}
        with np.load(r["source"]) as data:
            times=data["time"]
            poses=data["pose"]
            body_speed=data["true_twist"][:,0]
            actor=data["object_centers"][:,raw["object_names"].index("restart_3")]
        obj=next(o for o in c["spec"]["objects"] if o["name"]=="restart_3")
        for phase,offset in (("before_speed_change",.7),("after_speed_change",1.5)):
            step=next((s for s in trace if s["time_s"]>=c["onset"]+offset),None)
            snap=crossing_snapshot(step) if step else dict(status="episode_ended")
            reserve=snap.get("reserve_s")
            prediction=snap["status"] if reserve is None else ("room" if reserve>0 else "insufficient_room")
            confusion[phase+"_"+prediction][label]+=1
            if step:
                # State immediately before this policy command. Saved poses are post-step.
                tick=round(step["time_s"]/DT)
                i=int(np.searchsorted(np.rint(times/DT).astype(int),tick))-1
                co,si=np.cos(poses[i,2]),np.sin(poses[i,2])
                rot=np.array([[co,si],[-si,co]])
                truth=project_crossing(rot@(actor[i]-poses[i,:2]),rot@(actor[i]-actor[i-1])/DT,
                                       body_speed[i],obj["half_size"],obj.get("yaw",0.)-poses[i,2])
                reserve=truth["reserve_s"]
                pred=truth["status"] if reserve is None else ("room" if reserve>0 else "insufficient_room")
                confusion["truth_"+phase+"_"+pred][label]+=1
                snap["truth_at_same_instant"]=truth
            snapshots[phase]=snap
        values[k]=dict(outcome=label,snapshots=snapshots)
    return dict(cases=values,tables={k:dict(v) for k,v in confusion.items()})


def old_native():
    frozen=archive("frozen_comparison")
    recovered=archive("passage_recovery")
    sources={"selection":recovered["selection_panel"],"confirmation":frozen["episodes"]["v37"],
             "extension":frozen["extension"]["v37"]}
    old={}
    for panel,items in sources.items():
        for k,v in items.items():
            raw=read(Path(v["source"]).with_suffix(".json"))
            r=metrics(raw)
            if r["safe"]!=v["safe"] or r["time_s"]!=v["time_s"]:
                raise ValueError(f"Archive mismatch for {k}")
            old[panel+"/"+k]=r
    return old


def first_event(row):
    event=row["contact"][0] if row["contact"] else None
    return None if event is None else dict(pair=event["pair"],bodies=event["bodies"],time_s=event["physics_time_s"])


def plot(rows,refs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(cross,wall)=plt.subplots(1,2,figsize=(10.2,3.9),layout="constrained")
    for i,onset in enumerate((20.1,21.3)):
        y=[sum(rows[f"cross_{s}_{dx}_{onset}_{speed}"]["safe"] for s in SEEDS for speed in (.35,.6,.9))
           for dx in (-.35,0.,.35)]
        cross.plot([-.35,0.,.35],y,marker=("o","s")[i],color=("#176b73","#a4572a")[i],label=f"{onset} s release")
    cross.set(xlabel="Crossing line shift along course (m)",ylabel="Safe region passages / 9",
              ylim=(-.3,9.7),xticks=[-.35,0.,.35],yticks=range(0,10,2),title="Same three seeds and three target speeds")
    cross.legend(frameon=False)
    names=["four_a","four_b","far","spacing_0","spacing_1"]
    cols=["native","intent","detector","both","body","release_approach","release_exit"]
    grid=np.full((len(names),len(cols)),np.nan)
    for j,k in enumerate(names):
        for i,test in enumerate(cols):
            r=refs[k] if test=="native" else rows.get(k+"_"+test)
            if r:
                grid[j,i]=float(r["safe"])
                wall.text(i,j,"pass" if r["safe"] else "fail",ha="center",va="center",fontsize=8)
    from matplotlib.colors import ListedColormap
    wall.imshow(np.ma.masked_invalid(grid),cmap=ListedColormap(["#e6b1a0","#91cdba"]),vmin=0,vmax=1,aspect="auto")
    wall.set(yticks=range(len(names)),yticklabels=names,xticks=range(len(cols)),
             xticklabels=["Native","Intent RNG","Box RNG","Both RNGs","Leg reset seed","Release at entry","Release at exit"],
             title="Four-wall outcomes under paired changes")
    wall.tick_params(axis="x",labelrotation=34)
    for lab in wall.get_xticklabels():lab.set_ha("right")
    out=EVIDENCE/"frozen_failure_study_01.png"
    fig.savefig(out,dpi=155)
    plt.close(fig)
    return out.as_posix()


def preserve_paths(rows,conditions):
    samples={}
    limits={}
    for key,r in rows.items():
        with np.load(r["source"]) as a:
            # Include the last physics step even when termination falls between decimated samples.
            idx=np.unique(np.r_[np.arange(0,len(a["time"]),5),len(a["time"])-1])
            samples[key]=np.column_stack((a["time"][idx],a["pose"][idx],a["command"][idx],
                                          a["true_twist"][idx],a["heading_error"][idx],a["clearance"][idx])).astype(np.float32)
        if "prefix" in r:
            path=Path(conditions[key]["parent"]).as_posix()
            limits[path]=max(limits.get(path,0.),r["prefix"]["end_exclusive_s"])
    path_file=EVIDENCE/"frozen_failure_study_01_paths.npz"
    np.savez_compressed(path_file,**samples)
    index={}
    prefixes={}
    for i,(parent,end) in enumerate(limits.items()):
        id_=f"reference_{i}"
        index[parent]=id_
        with np.load(parent) as a:
            before=a["time"]<end
            prefixes[id_]=np.column_stack((a["time"][before],a["pose"][before],a["command"][before]))
    prefix_file=EVIDENCE/"frozen_failure_study_01_prefixes.npz"
    np.savez_compressed(prefix_file,**prefixes)
    return dict(path_file=path_file.as_posix(),path_columns=["command_time_s","post_step_x_m","post_step_y_m",
                "post_step_yaw_rad","forward_command_mps","turn_command_radps","actual_forward_mps",
                "actual_turn_radps","heading_error_rad","conservative_clearance_m"],
                path_sampling="Every fifth 20 ms physics row plus final row.",
                prefix_file=prefix_file.as_posix(),archived_prefixes=index)


def report():
    rows,conditions,counts={},{},{}
    for stage in STAGES:
        data=read(RUN/(stage+".json"))
        plans=read(RUN/(stage+"_plan.json"))
        if set(plans)!=set(data):
            raise ValueError(stage)
        rows.update(data)
        conditions.update({k:dict(c,stage=stage) for k,c in plans.items()})
        counts[stage]=len(data)
    old=old_native()
    refs={k.split("/",1)[1]:v for k,v in old.items() if k.split("/")[0]!="selection"}
    visibility=archive("encounter_visibility")
    paired={}
    groups=defaultdict(list)
    geometry={}
    for k,r in rows.items():
        c=conditions[k]
        groups[c["group"]].append(r)
        ref=c.get("reference")
        parent=None
        if c["group"] in ("wall_intent","static_stream","body_seed","long_deadline","sensing"):
            parent=refs.get(ref,old.get("selection/"+ref))
        elif c["group"] in ("yield_window","layout_interaction","matched_gap","matched_memory"):
            parent=rows[ref]
        elif c["group"]=="lost_track":
            parent=visibility["episodes"][ref]
        elif c["group"]=="wall_target":
            parent=old["selection/"+k.removesuffix("_"+c["contrast"])]
        if parent is not None:
            paired[k]=dict(native=parent["safe"],changed=r["safe"],native_s=parent["time_s"],changed_s=r["time_s"],
                           native_contact=first_event(parent),changed_contact=first_event(r))
        if c["group"]=="wall_return":
            masked=rows[k.split("_until_")[0]]
            with np.load(r["source"]) as a,np.load(masked["source"]) as b:
                n=min(len(a["time"]),len(b["time"]))
                changed=(a["time"][:n]>=c["restore_s"]) & np.any(a["command"][:n]!=b["command"][:n],axis=1)
                i=int(np.flatnonzero(changed)[0])
                t=float(a["time"][i])
                paired[k]=dict(restore_s=c["restore_s"],first_action_change_s=t,restored_cmd=a["command"][i].tolist(),
                               masked_cmd=b["command"][i].tolist(),prefix=compare_prefix(r,masked,t))
        if c["group"] in ("exit_geometry","legacy_caps","exit_followup"):
            geometry[k]=exit_space(c["spec"])
    diagnostics=crossing_analysis(rows,conditions)
    trials={k:{a:b for a,b in c.items() if a!="spec"} for k,c in conditions.items()}
    # The geometry is stored once when identical specs are reused across seeds or interventions.
    keys={}
    courses={}
    for k,c in conditions.items():
        serialized=json.dumps(c["spec"],sort_keys=True)
        if serialized not in keys:
            keys[serialized]=k
            courses[k]=c["spec"]
        trials[k]["course"]=keys[serialized]
    save_json(EVIDENCE/"frozen_failure_study_01.json",dict(
        checkpoint=WEIGHT.as_posix(),new_gradient_updates=0,new_physics_episodes=sum(counts.values()),
        counts_by_stage=counts,summary={k:summarize(v) for k,v in groups.items()},
        reference_panels={k:summarize([r for n,r in old.items() if n.startswith(k+"/")]) for k in ("selection","confirmation","extension")},
        preexisting_reference_rows=old,courses=courses,conditions=trials,episodes=rows,paired=paired,
        exit_geometry=geometry,crossing_snapshot=diagnostics,figure=plot(rows,refs),**preserve_paths(rows,conditions),
        scope="Frozen v37 in legged Go2 simulation. All opened conditions are development cases. "
              "No pooled estimate over different schedules, paired interventions or reused seeds. "
              "Four-wall RNG changes hold remaining streams fixed. Object yaw noise (3 degrees SD) "
              "and additional detection lag (0.10 s) are experiment settings, not sensor measurements. "
              "A finite reserve is lateral envelope arrival minus time until the projected robot tail clears "
              "the target assuming constant measured motion and heading. It is a descriptor, not a policy or a "
              "contact predictor. Ground-truth names select the target only for offline analysis or scheduled interventions. "
              "Zeroing velocity with a shifted center preserves the current center in age-compensating branches. "
              "Other branches can still use the altered raw center. Hiding a stale key masks one input slot and "
              "leaves the tracker untouched. Outcome labels prioritize contacts and separately retain boundary and tilt flags."))


if __name__=="__main__":
    report()

