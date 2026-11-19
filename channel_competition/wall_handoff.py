"""Frozen v37 in paired four-wall approaches, with transient pathway and action exchanges."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from common.go2.detection_association import DetectionAssociation
from channel_competition.frozen_failure_study import (
    BioNavigator, DT, EVIDENCE, ROOT, WEIGHT, archive, bio_simulation, compare_prefix, metrics, read, save_json)

RUN=ROOT/"results/wall_handoff_01"
FAMILIAR=(130201,127702,130202)
FRESH=(140101,140102,140103)


def course(first,gap,side):
    old=archive("frozen_failure_study")
    basis=old["conditions"]["far_130201_hide_second"]
    spec=deepcopy(old["courses"][basis["course"]])
    spec["start"][1]*=side
    spec["start"][2]*=side
    for j,wall in enumerate(spec["objects"]):
        wall["center"][0]=first if not j else wall["center"][0]+(first+gap-5.5)
        wall["center"][1]*=side
    return spec


def natural():
    cases={}
    for seed in FRESH:
        for side in (1,-1):
            for first in (2.5,3.7):
                for gap in (1.8,3.0):
                    k=f"{seed}_{side}_{first}_{gap}"
                    cases[k]=dict(seed=seed,side=side,first=first,gap=gap,spec=course(first,gap,side))
    return cases


def geometry_controls():
    cases={}
    for s in FRESH:
        for side in (1,-1):
            for mode,first in (("shorten_runup",3.7),("far_goal_forward",3.7),("near_goal_back",2.5)):
                spec=course(first,1.8,side)
                if mode=="shorten_runup":
                    spec["start"][0]+=1.2
                else:
                    delta=1.2 if mode=="far_goal_forward" else -1.2
                    spec["goal"][0]+=delta
                    spec["limits"][1]+=delta
                cases[f"{s}_{side}_{mode}"]=dict(seed=s,side=side,first=first,gap=1.8,spec=spec,geometry=mode)
    return cases


def rear_boundary():
    cases={}
    for seed in FRESH:
        for side in (1,-1):
            for mode,first in (("near_rear_farther",2.5),("short_runup_rear_closer",3.7)):
                spec=course(first,1.8,side)
                if first==2.5:
                    spec["limits"][0]-=1.2
                else:
                    spec["start"][0]+=1.2
                    spec["limits"][0]+=1.2
                cases[f"{seed}_{side}_{mode}"]=dict(seed=seed,side=side,first=first,gap=1.8,spec=spec,geometry=mode)
    return cases


def first_detection():
    geometries={**natural(),**geometry_controls(),**rear_boundary()}
    cases={}
    for seed in FRESH:
        for side in (1,-1):
            for label in ("2.5_1.8","3.7_1.8","shorten_runup","near_goal_back","short_runup_rear_closer","near_rear_farther"):
                key=f"{seed}_{side}_{label}"
                cases[key+"_measured"]=dict(geometries[key],align_first=True,baseline=key,comparison=label)
    return cases


def counterfactual(net,step_fn,ego,boxes,state,dt,rng,slot,kind):
    """All forks use the same predecision state and intent draw. Only the selected readout is changed."""
    hidden=boxes.clone()
    hidden[:,slot]=0.
    if kind=="hidden":
        return step_fn(ego,hidden,state,dt,generator=rng)
    if kind in ("body_drop","body_only"):
        field=net.body_field
        field_boxes=hidden if kind=="body_drop" else boxes
        policy_boxes=boxes if kind=="body_drop" else hidden
        with patch.object(net,"body_field",lambda e,b:field(e,field_boxes)):
            return step_fn(ego,policy_boxes,state,dt,generator=rng)
    original=net.local_goal_readout
    captured=[]
    def capture(*args):
        values=original(*args)
        captured.append(values)
        return values
    donor_rng=torch.Generator()
    donor_rng.set_state(rng.get_state())
    with patch.object(net,"local_goal_readout",capture):
        _,_,donor=step_fn(ego,hidden,state,dt,generator=donor_rng)
    if kind=="brake_drop":
        motor=net.motor_command
        def change(latent,neural):
            neural["motor_base_inhibition"]=donor["motor_base_inhibition"]
            return motor(latent,neural)
        with patch.object(net,"motor_command",change):
            return step_fn(ego,boxes,state,dt,generator=rng)
    index={"alignment_drop":3,"steer_drop":0}[kind]
    donor_values=iter(captured)
    def exchange(*args):
        values=list(original(*args))
        values[index]=next(donor_values)[index]
        return tuple(values)
    with patch.object(net,"local_goal_readout",exchange):
        return step_fn(ego,boxes,state,dt,generator=rng)


class HandoffNavigator(BioNavigator):
    def __init__(self,*args,case,names,log,**kwargs):
        super().__init__(*args,**kwargs)
        self.case,self.names,self.probes=case,names,log
        self.tick=None
        step_fn=self.model.step
        def altered(ego,boxes,state,dt,intervention=None,generator=None):
            c=self.case
            if "carry" in c:
                if self.tick==c["begin"]:
                    state=list(state)
                    for i in c["components"]:
                        state[i]=state[i].new_tensor(c["carry"][i])
                    self.probes.append([self.tick,c["components"]])
                    state=tuple(state)
                return step_fn(ego,boxes,state,dt,intervention,generator=generator)
            targets=[j for j,key in enumerate(self.slot_identities) if self.names.get(key)==c.get("object","wall_2")]
            if c.get("hide_prefix") and self.tick<c["begin"] and targets:
                boxes=boxes.clone()
                boxes[:,targets]=0.
            active=c["begin"]<=self.tick<c["end"]
            if active and targets and "donor" not in c:
                if len(targets)!=1:
                    raise ValueError("Target key is ambiguous in the intervention window")
                self.probes.append([self.tick,self.slot_identities[targets[0]]])
                return counterfactual(self.model,step_fn,ego,boxes,state,dt,generator,targets[0],c["probe"])
            return step_fn(ego,boxes,state,dt,intervention,generator=generator)
        self.model.step=altered
        if "donor" in case:
            with np.load(case["donor"]) as a:
                self.first_donor_tick=round(a["time"][0]/DT)
                self.donor_commands=a["command"].copy()

    def command(self,pose,twist,variance,tracks,step):
        self.tick=step
        proposed=super().command(pose,twist,variance,tracks,step)
        c=self.case
        if "donor" not in c or not c["begin"]<=step<c["end"]:
            return proposed
        ix=c["donor_begin"]+step-c["begin"]-self.first_donor_tick
        axis={"forward":0,"turn":1,"both":slice(None)}[c["probe"]]
        applied=proposed.copy()
        applied[axis]=self.donor_commands[ix,axis]
        self.previous=applied
        if self.last_step==step:
            self.trace[-1].update(command=applied.tolist(),proposed=proposed.tolist())
            self.probes.append([step,c["donor_begin"]+step-c["begin"]])
        return applied


def wall_anchor(row,first,offset=0.):
    # Convert the first post-step crossing into the first following policy decision.
    with np.load(row["source"]) as a:
        i=int(np.flatnonzero(a["pose"][:,0]>=first+offset)[0])
        reached=round(a["time"][i]/DT)+1
        initial=round(a["time"][0]/DT)
    return initial+5*((reached-initial+4)//5)


def actions(offset,duration,reverse=False):
    plan=read(RUN/"natural_plan.json")
    rows=read(RUN/"natural.json")
    cases={}
    for seed in FRESH:
        for side in (1,-1):
            hard=f"{seed}_{side}_3.7_1.8"
            other=f"{seed}_{side}_2.5_1.8"
            recipient,donor=(other,hard) if reverse else (hard,other)
            c=plan[recipient]
            start=wall_anchor(rows[recipient],c["first"],offset)
            donor_begin=wall_anchor(rows[donor],plan[donor]["first"],offset)
            for mode in ("forward","turn","both"):
                label=f"{recipient}_from_{donor}_{offset}_{duration}_{mode}"
                cases[label]=dict(c,probe=mode,begin=start,end=start+round(duration/DT),donor_begin=donor_begin,
                                  donor=rows[donor]["source"],parent=rows[recipient]["source"],
                                  recipient=recipient,donor_name=donor,offset_m=offset,duration_s=duration)
    return cases


def pathways():
    old=archive("frozen_failure_study")
    cases={}
    for seed in FAMILIAR:
        n=f"far_{seed}_hide_second_until_5.5"
        ref=old["episodes"][n]["source"]
        for prefix in ("restored","native"):
            parent=ref if prefix=="restored" else old["conditions"][n]["parent"]
            for mode in ("alignment_drop","steer_drop","body_drop","brake_drop"):
                cases[f"{seed}_{prefix}_{mode}"]=dict(seed=seed,side=1,first=3.7,gap=1.8,spec=course(3.7,1.8,1),
                    begin=277,end=327,probe=mode,hide_prefix=prefix=="restored",parent=parent)
    return cases


def transfer():
    rows=read(RUN/"natural.json")
    plan=read(RUN/"natural_plan.json")
    cases={}
    for k,c in plan.items():
        times=(("main",5.54),)
        if c["first"]==3.7 and c["gap"]==1.8:
            times+=(("early",4.54),("late",6.54),("first_wall",5.54))
        for label,t in times:
            start=round(t/DT)
            cases[k+"_alignment_"+label]=dict(c,probe="alignment_drop",begin=start,end=start+50,
                object="wall_1" if label=="first_wall" else "wall_2",parent=rows[k]["source"],recipient=k)
    return cases


def pivot():
    # The archived first-reverse tick is the actual decision tick, not the first held command in the body log.
    signals=read(RUN/"signals.json")
    plan=read(RUN/"natural_plan.json")
    rows=read(RUN/"natural.json")
    cases={}
    for s in FRESH:
        for side in (1,-1):
            hard=f"{s}_{side}_3.7_1.8"
            easy=f"{s}_{side}_2.5_1.8"
            for recipient in (hard,easy):
                start=int(next(iter(signals[recipient]["decisions"])))
                base=dict(plan[recipient],recipient=recipient,begin=start,end=start+50,parent=rows[recipient]["source"])
                cases[recipient+"_reverse_alignment"]=dict(base,probe="alignment_drop")
                if recipient==hard:
                    donor_begin=int(next(iter(signals[easy]["decisions"])))
                    for axis in ("forward","turn","both"):
                        cases[hard+"_reverse_"+axis]=dict(base,probe=axis,donor_name=easy,donor=rows[easy]["source"],
                                                         donor_begin=donor_begin)
    return cases


def durations():
    # Complete the two-anchor, two-duration comparison for paired forward and turn commands.
    cases={k:c for k,c in actions(0.,1.).items() if c["probe"]=="both"}
    for k,c in read(RUN/"pivot_plan.json").items():
        if c["probe"]=="both":
            cases[k+"_4s"]=dict(c,end=c["begin"]+200)
    return cases


def state_exchange():
    states=read(RUN/"pivot_states.json")
    plan=read(RUN/"natural_plan.json")
    rows=read(RUN/"natural.json")
    cases={}
    for seed in FRESH:
        for side in (1,-1):
            tight=f"{seed}_{side}_3.7_1.8"
            short=f"{seed}_{side}_2.5_1.8"
            for recipient,donor in ((tight,short),(short,tight)):
                start=states[recipient]["tick"]
                for label,ix in (("population",[0,1,2]),("intention",[3]),("both_state",[0,1,2,3])):
                    cases[recipient+"_state_"+label]=dict(plan[recipient],begin=start,end=start+1,probe=label,
                        carry=states[donor]["before"],components=ix,parent=rows[recipient]["source"],
                        recipient=recipient,donor_name=donor)
    return cases


def simulate(job):
    name,c=job
    out=RUN/"episodes"/name
    out.mkdir(parents=True,exist_ok=True)
    path=out/"result.json"
    if path.exists():
        return read(path)
    torch.set_num_threads(1)
    plan=bio_simulation.protocol("object_axis")
    plan.update(bio_checkpoint=str(WEIGHT),sampling_mode="deployment",intent_seed=c["seed"]+100,
                deadline_s=110.,align_start_after_warmup=True,stop_on_contact=True,
                associate_detections=True,remember_box_axes=True,
                align_first_detection_to_localization=c.get("align_first",False))
    names={}
    monitor=[]
    nav=BioNavigator
    if "probe" in c:
        nav=partial(HandoffNavigator,case=c,names=names,log=monitor)
    with patch.object(bio_simulation,"BioNavigator",nav):
        if "probe" in c:
            associate=DetectionAssociation.update
            def label(tracker,frames,tracks,history):
                identified=associate(tracker,frames,tracks,history)
                for frame,result in zip(frames,identified,strict=True):
                    for raw,box in zip(frame["detections"],result["detections"],strict=True):
                        names[box["identity"]]=raw["identity"]
                return identified
            with patch.object(DetectionAssociation,"update",label):
                raw=bio_simulation.navigate((out,c["spec"],c["seed"],plan,None,False))
        else:
            raw=bio_simulation.navigate((out,c["spec"],c["seed"],plan,None,False))
    result=metrics(raw)
    result["two_walls_safe"]=both_walls(raw)
    if "probe" in c:
        result["interventions"]=monitor
        end=c["begin"]*DT
        if "hide_prefix" not in c or Path(c["parent"]).is_file():
            result["prefix"]=compare_prefix(result,dict(source=c["parent"]),end)
        else:
            phase="restored" if c["hide_prefix"] else "native"
            with np.load(EVIDENCE/"wall_handoff_01_inputs.npz") as pack,np.load(result["source"]) as a:
                use=a["time"]<end
                np.testing.assert_array_equal(np.column_stack((a["time"][use],a["pose"][use],a["command"][use])),
                                              pack[f"prefix_{c['seed']}_{phase}"])
                result["prefix"]=dict(identical_commands_and_poses=True,end_exclusive_s=end,ticks=int(use.sum()))
    if "donor" in c:
        with np.load(result["source"]) as a,np.load(c["donor"]) as b:
            ticks=np.rint(a["time"]/DT).astype(int)
            use=(ticks>=c["begin"])&(ticks<c["end"])
            donor_ticks=ticks[use]-c["begin"]+c["donor_begin"]
            ix=donor_ticks-round(b["time"][0]/DT)
            axis={"forward":0,"turn":1,"both":slice(None)}[c["probe"]]
            np.testing.assert_array_equal(a["command"][use,axis],b["command"][ix,axis])
            result["exact_command_ticks"]=len(ix)
    save_json(path,result)
    return result


def both_walls(raw):
    from common.go2.completion import obstacle_tail_clearances
    from common.go2.geometry import footprint_boundary_clearance
    spec=raw["spec"]
    walls=spec["objects"][:2]
    with np.load(raw["source"]) as a:
        gaps=obstacle_tail_clearances(a["pose"],spec["start"],spec["goal"],
            np.array([o["center"] for o in walls]),np.array([o["half_size"] for o in walls]),
            np.array([o.get("yaw",0.) for o in walls]))
        cleared=np.flatnonzero((gaps>0.).all(axis=1))
        if not len(cleared):
            return None
        end=cleared[0]+1
        t=float(a["time"][end-1]+DT)
        if (any(e["physics_time_s"]<=t for e in raw["contact_events"])
                or (a["tilt"][:end]>.35).any()
                or (footprint_boundary_clearance(a["pose"][:end],spec["limits"])<0.).any()):
            return None
        return t


def batch(stage,cases,workers):
    RUN.mkdir(exist_ok=True,parents=True)
    save_json(RUN/(stage+"_plan.json"),cases)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=dict(zip(cases,pool.map(simulate,cases.items()),strict=True))
    save_json(RUN/(stage+".json"),rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    stages=dict(natural=natural,pathways=pathways,actions=lambda:actions(0.,4.),transfer=transfer,
                reverse_actions=lambda:actions(0.,4.,reverse=True),pivot=pivot,state_exchange=state_exchange,
                durations=durations,geometry_controls=geometry_controls,rear_boundary=rear_boundary,
                first_detection=first_detection)
    parser.add_argument("stage",choices=stages)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--archived",action="store_true",help="Use the saved plan and predecision state donors.")
    parser.add_argument("--case",help="Run one condition without replacing the stage summary.")
    args=parser.parse_args()
    if args.archived:
        data=archive("wall_handoff")
        cases={k:dict(c,spec=data["courses"][c["course"]]) for k,c in data["conditions"].items() if c["stage"]==args.stage}
        for c in cases.values():
            if "components" in c:
                c["carry"]=data["pivot_states"][c["donor_name"]]["before"]
    else:
        cases=stages[args.stage]()
    if args.case:
        simulate((args.case,cases[args.case]))
    else:
        batch(args.stage,cases,args.workers)

