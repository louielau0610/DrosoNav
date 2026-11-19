"""Frozen v37 responses to a mid-crossing velocity change and missing target detections."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from common.go2.dynamic_sensing import ObstacleDetections
from common.go2.localization import DT
from channel_competition.encounter_order import (
    BioNavigator, EVIDENCE, ROOT, WEIGHT, ReferenceReplay, bio_simulation, compare_prefix, outcome,
    read, release, save_json, target)

RUN = ROOT/"results/encounter_visibility_01"
SEEDS = (136101,136102,136301,136302)
SPEEDS = dict(slow=.35,steady=.60,fast=.90)
SWITCH_AFTER = .9
TARGET = "restart_3"


def new_schedule(spec,onset,speed):
    spec = release(spec,onset)
    if speed==SPEEDS["steady"]:
        return spec
    motion = target(spec)["motion"]
    times,offsets = motion["times"],motion["offsets"]
    leg = offsets[2][1]-offsets[1][1]
    start,old_end = times[1:3]
    first_delta = leg*SWITCH_AFTER/(old_end-start)
    new_end = start+SWITCH_AFTER+abs(leg-first_delta)/speed
    motion["times"] = [*times[:2],start+SWITCH_AFTER,new_end,*[new_end+t-old_end for t in times[3:]]]
    motion["offsets"] = [*offsets[:2],[offsets[1][0],offsets[1][1]+first_delta],*offsets[2:]]
    return spec


def center_order(row):
    # Earlier restart scenes have a single outbound segment. Here it can have two.
    result = outcome(row)
    if result["robot_crossing"] is None:
        return result
    obj=target(row["spec"])
    motion=obj["motion"]
    y=np.array(motion["offsets"])[:,1]+obj["center"][1]
    t=np.array(motion["times"])
    change=np.diff(y)
    outbound=np.flatnonzero(change*np.sign(change[1])>0)
    robot_s,lateral=result["robot_crossing"]
    stamp=None
    for i in outbound:
        fraction=(lateral-y[i])/change[i]
        if 0<=fraction<=1:
            stamp=float(t[i]+fraction*(t[i+1]-t[i]))
            break
    result.update(actor_cross_s=stamp,margin_s=None if stamp is None else stamp-robot_s,
                  order="unresolved" if stamp is None else "robot_first" if stamp>robot_s else "actor_first",
                  actor_cross_observed=stamp is not None and stamp<=row["elapsed_s"])
    return result


class TargetGap(ObstacleDetections):
    """Drop selected delivered measurements according to their acquisition timestamp."""
    def __init__(self,seed,*,window,log):
        super().__init__(seed)
        self.window=window
        self.log=log

    def sample(self,pose,centers,objects,walls,step):
        frames=super().sample(pose,centers,objects,walls,step)
        if self.window is None:
            return frames
        lo,hi=self.window
        for frame in frames:
            detections=frame["detections"]
            if not any(box["identity"]==TARGET for box in detections):
                continue
            if lo<=frame["step"]<hi:
                frame["detections"]=[box for box in detections if box["identity"]!=TARGET]
                self.log["removed"].append([frame["step"],step])
                self.log["active"]=True
            elif self.log["active"]:
                self.log["restored_tick"]=step
                self.log["active"]=False
        return frames


class WindowReplay(ReferenceReplay):
    """Apply another v37 run's commands within fixed physics ticks, then resume feedback."""
    def __init__(self,*args,ticks,component=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.ticks=ticks
        self.component=component

    def command(self,pose,twist,variance,tracks,step):
        if not self.ticks[0]<=step<self.ticks[1]:
            return BioNavigator.command(self,pose,twist,variance,tracks,step)
        if self.component is None:
            return super().command(pose,twist,variance,tracks,step)
        proposed=BioNavigator.command(self,pose,twist,variance,tracks,step)
        applied=proposed.copy()
        applied[self.component]=self.commands[step-self.first_tick,self.component]
        self.previous=applied
        if self.last_step==step:
            self.trace[-1].update(proposed=proposed.tolist(),command=applied.tolist())
        return applied


class GapProbe(BioNavigator):
    def __init__(self,*args,log,mode,key,probe_window=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.gap=log
        self.mode_name=mode
        self.key=key
        self.probe_window=probe_window

    def observation(self,pose,twist,variance,tracks,step):
        ego,boxes=super().observation(pose,twist,variance,tracks,step)
        active=(self.probe_window[0]<=step<self.probe_window[1] if self.probe_window else self.gap["active"])
        if not active or self.key not in self.slot_identities:
            return ego,boxes
        j=self.slot_identities.index(self.key)
        if self.mode_name in ("no_velocity","both"):
            boxes=boxes.clone()
            boxes[0,j,2:4]=0
        if self.mode_name in ("no_history","both","no_approach","no_background"):
            # The prior state is in previous-step slot order. All other tracks and states continue.
            state=list(self.state)
            mask=state[4]==self.key
            if self.mode_name!="no_background":
                state[5]=state[5].masked_fill(mask,0.)
            if self.mode_name!="no_approach":
                state[6]=state[6].masked_fill(mask,1.)
            self.state=tuple(state)
        self.gap["probe_ticks"].append(step)
        return ego,boxes


def simulate(job):
    name,case=job
    folder=RUN/"episodes"/name
    folder.mkdir(parents=True,exist_ok=True)
    result_path=folder/"result.json"
    if result_path.is_file():
        return read(result_path)
    torch.set_num_threads(1)
    gap=dict(removed=[],restored_tick=None,active=False,probe_ticks=[])
    window=case.get("window")
    plan=bio_simulation.protocol("object_axis")
    plan.update(bio_checkpoint=str(WEIGHT),sampling_mode="deployment",intent_seed=case["seed"]+100,
                align_start_after_warmup=True,deadline_s=110.,stop_on_contact=True,associate_detections=True,
                remember_box_axes=True)
    detector=partial(TargetGap,window=window,log=gap)
    navigator=(partial(GapProbe,log=gap,key=case["key"],mode=case["mode"],probe_window=case.get("probe_window"))
               if "key" in case else BioNavigator)
    if "donor" in case:
        donor=read(RUN/"episodes"/case["donor"]/"result.json")
        navigator=partial(WindowReplay,reference=donor,ticks=case["command_ticks"],component=case.get("component"))
    with patch.object(bio_simulation,"ObstacleDetections",detector),patch.object(bio_simulation,"BioNavigator",navigator):
        row=bio_simulation.navigate((folder,case["spec"],case["seed"],plan,None,False))
    result=center_order(row)
    result.update(gap=gap,wall_seconds=row["wall_seconds"],simulated_seconds=row["simulated_seconds"])
    if "donor" in case:
        first,last=case["command_ticks"]
        with np.load(row["source"]) as actual,np.load(donor["source"]) as prior:
            ticks=np.rint(actual["time"]/DT).astype(int)
            mask=(ticks>=first)&(ticks<last)
            source_ticks=np.rint(prior["time"]/DT).astype(int)
            idx=np.searchsorted(source_ticks,ticks[mask])
            np.testing.assert_array_equal(source_ticks[idx],ticks[mask])
            axis=case.get("component",slice(None))
            np.testing.assert_array_equal(prior["command"][idx,axis],actual["command"][mask,axis])
            result["exact_replay_ticks"]=int(mask.sum())
        recipient=read(RUN/"episodes"/case["recipient"]/"result.json")
        result["command_prefix"]=compare_prefix(row,recipient,first*DT)
    if gap["removed"] or case.get("probe_window"):
        first_tick=gap["removed"][0][1] if gap["removed"] else case["probe_window"][0]
        start=first_tick*DT
        reference=read(RUN/"episodes"/case["parent"]/"result.json")
        result["prefix"]=compare_prefix(row,reference,start)
        trace=read(row["controller"]["trace"])
        last_tick=case["probe_window"][1] if case.get("probe_window") else gap["restored_tick"]
        end=last_tick*DT if last_tick is not None else row["elapsed_s"]+DT
        samples=[s for s in trace if start<=s["time_s"]<end]
        info=[]
        for s in samples:
            j=s["evaluation_object_names"].index(TARGET) if TARGET in s["evaluation_object_names"] else None
            if j is not None:
                box=s["objects"][j]
                info.append(dict(t=s["time_s"],key=s["object_identities"][j],age=2*box[5],
                    speed=float(1.2*np.linalg.norm(box[2:4])),cmd=s["command"],approach=s["object_approach"][j],
                    background=s["object_background"][j],response=s["object_response"][j],drive=s["passage_activity"][j]))
            if "key" in case and round(s["time_s"]/DT) in gap["probe_ticks"]:
                slot=s["object_identities"].index(case["key"])
                if s["evaluation_object_names"][slot]!=TARGET:
                    raise ValueError("Anonymous key changed identity during the probe")
        result.update(gap_decisions=len(samples),target_samples=info)
    save_json(result_path,result)
    return result


def batch(stage,cases,workers):
    RUN.mkdir(parents=True,exist_ok=True)
    save_json(RUN/(stage+"_plan.json"),cases)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=dict(zip(cases,pool.map(simulate,cases.items()),strict=True))
    save_json(RUN/(stage+".json"),rows)
    return rows


def native(workers):
    old=read(EVIDENCE/"encounter_order_01.json")
    cases={}
    for seed in SEEDS:
        source=(old["conditions"]["134101_matched"] if seed<136300 else old["mirror_plan"]["134301_matched"])
        for phase,onset in (("matched",20.1),("edge",21.3)):
            for label,speed in SPEEDS.items():
                name=f"{seed}_{phase}_{label}"
                cases[name]=dict(seed=seed,spec=new_schedule(source["spec"],onset,speed),phase=phase,
                                 onset=onset,speed=speed)
    batch("native",cases,workers)


def gaps(workers):
    cases={}
    for name,c in read(RUN/"native_plan.json").items():
        if c["phase"]!="edge":
            continue
        for label,offset,length in (("during",.7,.8),("short",.7,.4),("startup",-.1,.8)):
            if label!="during" and c["speed"]!=.6:
                continue
            start=round((c["onset"]+offset)/DT)
            cases[name+"_"+label]=dict(c,parent=name,window=[start,start+round(length/DT)])
    batch("gaps",cases,workers)


def mechanisms(workers):
    rows=read(RUN/"gaps.json")
    cases={}
    for name,c in read(RUN/"gaps_plan.json").items():
        if not name.endswith("_during"):
            continue
        samples=rows[name].get("target_samples",[])
        if not samples:
            continue
        for mode in ("no_velocity","no_history","both"):
            cases[name+"_"+mode]=dict(c,key=samples[0]["key"],mode=mode,parent=name)
    batch("mechanisms",cases,workers)


def action_swaps(workers):
    native_plan=read(RUN/"native_plan.json")
    gap_plan=read(RUN/"gaps_plan.json")
    cases={}
    for seed in SEEDS:
        steady=f"{seed}_matched_steady"
        reference=read(RUN/"episodes"/steady/"result.json")
        # End on the first policy decision after the donor's tail clears the third object.
        trace=read(read(Path(reference["source"]).with_suffix(".json"))["controller"]["trace"])
        decisions=[round(s["time_s"]/DT) for s in trace]
        first=next(t for t in decisions if t*DT>=native_plan[steady]["onset"]+SWITCH_AFTER)
        last=next(t for t in decisions if t*DT>reference["tail_clear_s"])
        for label in ("slow","fast"):
            recipient=f"{seed}_matched_{label}"
            cases[recipient+"_steady_commands"]=dict(native_plan[recipient],donor=steady,recipient=recipient,
                                                        command_ticks=[first,last])
        full=f"{seed}_edge_slow"
        gap=full+"_during"
        samples=read(RUN/"episodes"/gap/"result.json")["target_samples"]
        first=round(samples[0]["t"]/DT)
        last=round(samples[-1]["t"]/DT)+5
        for recipient,donor,plan in ((full,gap,native_plan),(gap,full,gap_plan)):
            cases[recipient+"_swapped"]=dict(plan[recipient],recipient=recipient,donor=donor,command_ticks=[first,last])
    batch("action_swaps",cases,workers)


def split_history(workers):
    gaps=read(RUN/"gaps.json")
    cases={}
    for name,c in read(RUN/"gaps_plan.json").items():
        if not name.endswith("_during"):
            continue
        row=gaps[name]
        key=row["target_samples"][0]["key"]
        for mode in ("no_approach","no_background"):
            cases[name+"_"+mode]=dict(c,key=key,mode=mode,parent=name)
        full=c["parent"]
        cases[full+"_visible_reset"]=dict(c,key=key,mode="no_history",window=None,parent=full,
                                          probe_window=[row["gap"]["removed"][0][1],row["gap"]["restored_tick"]])
    batch("split_history",cases,workers)


def recovery_swaps(workers):
    cases={}
    for name,c in read(RUN/"action_swaps_plan.json").items():
        if not name.endswith("_swapped"):
            continue
        first,last=c["command_ticks"]
        cases[name+"_after_return"]=dict(c,command_ticks=[last,2*last-first])
    batch("recovery_swaps",cases,workers)


def motor_components(workers):
    cases={}
    for name,c in read(RUN/"recovery_swaps_plan.json").items():
        if c.get("window"):
            continue
        for axis,label in enumerate(("forward","turn")):
            cases[name+"_"+label]=dict(c,component=axis)
    batch("motor_components",cases,workers)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    stages=dict(native=native,gaps=gaps,mechanisms=mechanisms,action_swaps=action_swaps,
                split_history=split_history,recovery_swaps=recovery_swaps,motor_components=motor_components)
    parser.add_argument("stage",choices=stages)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    stages[args.stage](args.workers)

