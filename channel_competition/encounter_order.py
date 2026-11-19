"""Frozen v37 third-mover timing sweep with seed-matched delayed-release references."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from channel_competition import bio_simulation, object_motion
from channel_competition.bio_navigation import BioNavigator
from channel_competition.encounter_attribution import compare_prefix
from channel_competition.encounter_learning import read
from common.experiment import save_json

ROOT = Path("channel_competition")
RUN = ROOT/"results/encounter_order_01"
EVIDENCE = ROOT/"evidence"
WEIGHT = ROOT/"models/passage_recovery_01/brief.pt"
SEEDS = (134101,134102)
OFFSETS = dict(early=-2.,matched=0.,late=2.)


def target(spec):
    return next(o for o in spec["objects"] if o["name"] in ("restart_3","crossing_3"))


def release(spec,onset):
    spec = deepcopy(spec)
    times = target(spec)["motion"]["times"]
    times[1:] = [t+onset-times[1] for t in times[1:]]
    return spec


def load_path(row):
    with np.load(row["source"]) as a:
        target_index = row["object_names"].index(target(row["spec"])["name"])
        return (a["time"]+.02,a["pose"],a["object_centers"][:,target_index],
                a["command"],a["true_twist"])


def crossing(t,xy,x):
    ii = np.flatnonzero((xy[1:,0]>=x)&(xy[:-1,0]<x))
    if not len(ii):
        return None
    i = ii[0]
    f = (x-xy[i,0])/(xy[i+1,0]-xy[i,0])
    return float(t[i]+f*(t[i+1]-t[i])),float(xy[i,1]+f*(xy[i+1,1]-xy[i,1]))


def outcome(row):
    obj = target(row["spec"])
    t,pose,actor,cmd,twist = load_path(row)
    x = obj["center"][0]
    passed = crossing(t,pose,x)
    distance = np.linalg.norm(pose[:,:2]-actor,axis=1)
    i = int(distance.argmin())
    onset = obj["motion"]["times"][1] if obj["name"]=="restart_3" else None
    data = dict(safe=row["safe_completed"],time_s=row["elapsed_s"],seed=row["seed"],contact=row["contact_events"][:1],
                onset_s=onset,closest_m=float(distance[i]),closest_s=float(t[i]),robot_crossing=passed,
                tail_clear_s=row["true_object_passages"][obj["name"]]["first_tail_clear_s"],
                source=Path(row["source"]).as_posix())
    if passed:
        robot_time,y = passed
        # Crossings of the actor center through the actual robot crossing ordinate.
        d = actor[:,1]-y
        hits = np.flatnonzero(d[1:]*d[:-1]<=0)
        stamps = [float(t[j]-d[j]*(t[j+1]-t[j])/(d[j+1]-d[j])) for j in hits if d[j]!=d[j+1]]
        if onset is not None:
            start,finish = obj["motion"]["times"][1:3]
            y0 = obj["center"][1]
            travel = obj["motion"]["offsets"][2][1]
            fraction = (y-y0)/travel
            actor_time = start+(finish-start)*fraction if 0<=fraction<=1 else None
        else:
            # The next traversal can be closer than the last observed one even when
            # the robot completes first. Use the schedule strictly for evaluation.
            motion=obj["motion"]
            knots=np.array(motion["times"])
            dy=np.array(motion["offsets"])[:,1]+obj["center"][1]-y
            cycle=int(robot_time//knots[-1])
            legs=np.flatnonzero((dy[:-1]*dy[1:]<=0)&(dy[:-1]!=dy[1:]))
            cycles=range(max(0,cycle-1),cycle+2) if motion.get("repeat") else (0,)
            traversals=[float(k*knots[-1]+knots[j]-dy[j]*(knots[j+1]-knots[j])/(dy[j+1]-dy[j]))
                        for k in cycles for j in legs]
            actor_time=min(traversals,key=lambda a:abs(a-robot_time)) if traversals else None
            data["previous_actor_cross_s"]=max((s for s in traversals if s<=robot_time),default=None)
            data["next_actor_cross_s"]=min((s for s in traversals if s>robot_time),default=None)
        data.update(actor_cross_s=actor_time,actor_cross_observed=bool(actor_time is not None and any(abs(a-actor_time)<.06 for a in stamps)),
                    margin_s=None if actor_time is None else actor_time-robot_time,
                    order="unresolved" if actor_time is None else "robot_first" if actor_time>robot_time else "actor_first")
    else:
        data["order"]="unresolved"
    if onset is not None and t[0]<=onset<=t[-1]:
        j = int(np.searchsorted(t,onset))
        data.update(start_distance_m=float(distance[j]),robot_x_at_onset=float(pose[j,0]),forward_at_onset_mps=float(twist[j,0]))
    return data


def simulate(job):
    label,spec,seed,change = job
    folder = RUN/label
    folder.mkdir(parents=True,exist_ok=True)
    dst=folder/"outcome.json"
    if dst.is_file():
        return read(dst)
    plan = bio_simulation.protocol("object_axis")
    plan.update(bio_checkpoint=str(WEIGHT),align_start_after_warmup=True,sampling_mode="deployment",
                deadline_s=110.,stop_on_contact=True,associate_detections=True,remember_box_axes=True,
                intent_seed=seed+100)
    if change and change["kind"]=="replay":
        navigator = partial(ReferenceReplay,reference=change["reference"])
    else:
        navigator = partial(SelectiveBranch,change=change) if change else BioNavigator
    with patch.object(bio_simulation,"BioNavigator",navigator):
        row = bio_simulation.navigate((folder,spec,seed,plan,None,False))
    result = outcome(row)
    if change and change["kind"]!="replay":
        result["prefix"] = compare_prefix(row,change["reference"],change["start"])
        trace = read(row["controller"]["trace"])
        affected = [s for s in trace if change["start"]<=s["time_s"]<change["start"]+3 and change["key"] in s["object_identities"]]
        name=change.get("object","restart_3")
        if any(s["evaluation_object_names"][s["object_identities"].index(change["key"])]!=name for s in affected):
            raise ValueError("Target identity switched during the intervention")
        result["identified_decisions"]=len(affected)
    save_json(dst,result)
    return result


class ReferenceReplay(BioNavigator):
    """Physically execute the delayed-release v37 commands on the altered actor schedule."""
    def __init__(self,*args,reference,**kwargs):
        super().__init__(*args,**kwargs)
        with np.load(reference["source"]) as raw:
            self.first_tick = round(raw["time"][0]/.02)
            self.commands = raw["command"].copy()

    def command(self,pose,twist,variance,tracks,step):
        proposed = super().command(pose,twist,variance,tracks,step)
        index = step-self.first_tick
        if 0<=index<len(self.commands):
            applied = self.commands[index].copy()
            self.previous = applied
            if self.last_step==step:
                self.trace[-1].update(proposed=proposed.tolist(),command=applied.tolist())
            return applied
        return proposed


class SelectiveBranch(BioNavigator):
    def __init__(self,*args,change,**kw):
        super().__init__(*args,**kw)
        self.change = change
        self.mask = None
        original = self.model.forward_withdrawal
        def withdraw(fields,native,travel,turn):
            amount = original(fields,native,travel,turn)
            if self.mask is None or change["kind"]!="remove_drive":
                return amount
            return torch.where(self.mask,torch.ones_like(amount),amount)
        self.model.forward_withdrawal = withdraw

    def observation(self,*args):
        ego,boxes = super().observation(*args)
        t = args[-1]*.02
        c = self.change
        self.mask = boxes[...,12]==c["key"] if c["start"]<=t<c["start"]+3 else None
        if self.mask is not None and c["kind"]=="mask_velocity":
            boxes = boxes.clone()
            boxes[...,2:4] = torch.where(self.mask[...,None],0.,boxes[...,2:4])
        return ego,boxes

    def command(self,*args):
        original = object_motion.object_history
        def changed(keys,moving,sources,previous,dt,floor,bounds):
            return competing_background(original,self.mask,keys,moving,sources,previous,dt,floor,bounds)
        if self.change["kind"]=="share_background":
            with patch.object(object_motion,"object_history",changed):
                return super().command(*args)
        return super().command(*args)


def competing_background(original,mask,keys,moving,sources,previous,dt,floor,bounds):
    state,contrast,response = original(keys,moving,sources,previous,dt,floor,bounds)
    if mask is None:
        return state,contrast,response
    matches = object_motion.same_tracks(keys,previous[0])
    aligned = (matches.to(moving.dtype)*previous[2][:,None,:]).sum(-1)
    donors = torch.minimum(aligned,moving).masked_fill(mask,0.).amax(-1,keepdim=True)
    contrast = torch.where(mask,torch.minimum(contrast,moving-donors),contrast)
    near = object_motion.smooth_fraction(state[1],floor,2.*floor)
    replacement = near*object_motion.smooth_fraction(contrast,*bounds)*(keys>0)
    return state,contrast,torch.where(mask,replacement,response)


def run_jobs(jobs,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(zip((j[0] for j in jobs),pool.map(simulate,jobs),strict=True))


def sweep(workers):
    archive = read(EVIDENCE/"passage_recovery_01.json")
    template = archive["freeze"]["conditions"]["restart"][0]["spec"]
    refs = run_jobs([(f"reference_{s}",release(template,105.),s,None) for s in SEEDS],workers)
    jobs,plan = [],{}
    for seed in SEEDS:
        ref = refs[f"reference_{seed}"]
        if not ref["safe"]:
            raise RuntimeError("Reference failed before phase calibration")
        tref,yref = ref["robot_crossing"]
        actor = target(template)
        dt = (actor["motion"]["times"][2]-actor["motion"]["times"][1])*(yref-actor["center"][1])/actor["motion"]["offsets"][2][1]
        for label,offset in OFFSETS.items():
            key=f"{seed}_{label}"
            onset=round(tref-dt+offset,2)
            spec=release(template,onset)
            jobs.append((key,spec,seed,None))
            plan[key]=dict(seed=seed,spec=spec,reference_time_s=tref,reference_y_m=yref,nominal_margin_s=offset)
    save_json(RUN/"plan.json",plan)
    save_json(RUN/"sweep.json",run_jobs(jobs,workers))


def branches(workers,followup=False,mirror=False):
    rows,plan = read(RUN/"sweep.json"),read(RUN/"plan.json")
    if mirror:
        rows,plan = read(RUN/"mirror.json"),read(RUN/"mirror_plan.json")
    elif followup:
        rows = {**rows,**read(RUN/"boundary.json")}
        plan = {**plan,**read(RUN/"boundary_plan.json")}
    jobs,details = [],{}
    for key,r in rows.items():
        kinds = ["remove_drive","share_background"]
        if mirror:
            if not key.endswith("matched"):
                continue
            kinds=["mask_velocity"]
        if followup:
            kinds = kinds if "plus" in key else []
            if key.endswith(("matched","plus12")):
                kinds.append("mask_velocity")
            if not kinds:
                continue
        phys = read(Path(r["source"]).with_suffix(".json"))
        trace = read(phys["controller"]["trace"])
        eligible=[s for s in trace if s["time_s"]>=r["onset_s"] and "restart_3" in s["evaluation_object_names"]
                  and s["time_s"]<(r["tail_clear_s"] or r["time_s"])]
        for s in eligible:
            slot=s["evaluation_object_names"].index("restart_3")
            if s["motion_reliability"][slot]>.2:
                for kind in kinds:
                    change=dict(start=s["time_s"],key=s["object_identities"][slot],kind=kind,reference=dict(source=r["source"]))
                    name=key+"_"+kind
                    jobs.append((name,plan[key]["spec"],r["seed"],change))
                    details[name]=change
                break
    stage = "mirror_cuts" if mirror else "followup" if followup else "branches"
    save_json(RUN/(stage+"_plan.json"),details)
    save_json(RUN/(stage+".json"),run_jobs(jobs,workers))


def boundary(workers):
    base = read(RUN/"plan.json")
    plan = {}
    jobs = []
    for seed in SEEDS:
        case = base[f"{seed}_matched"]
        spec = case["spec"]
        for offset in (.6,1.2):
            key = f"{seed}_plus{int(10*offset)}"
            shifted = release(spec,target(spec)["motion"]["times"][1]+offset)
            plan[key] = dict(case,spec=shifted,nominal_margin_s=offset)
            jobs.append((key,shifted,seed,None))
    save_json(RUN/"boundary_plan.json",plan)
    save_json(RUN/"boundary.json",run_jobs(jobs,workers))


def replay(workers):
    plan = {**read(RUN/"plan.json"),**read(RUN/"boundary_plan.json")}
    jobs = []
    for key,c in plan.items():
        ref = read(RUN/f"reference_{c['seed']}"/"outcome.json")
        jobs.append((key+"_replay",c["spec"],c["seed"],dict(kind="replay",reference=ref)))
    save_json(RUN/"replay.json",run_jobs(jobs,workers))


def mirrored(workers):
    discovery = read(RUN/"plan.json")
    template = deepcopy(discovery[f"{SEEDS[0]}_matched"]["spec"])
    template["name"] += "_mirror_probe"
    template["mirror"] *= -1
    for field in ("start","goal"):
        template[field][1] *= -1
        template[field][2] *= -1
    for obj in template["objects"]:
        obj["center"][1] *= -1
        obj["yaw"] *= -1
        for offset in obj.get("motion",{}).get("offsets",[]):
            offset[1] *= -1
    plan,jobs={},[]
    for seed in (134301,134302):
        for label,stamp in (("reference",105.),("matched",target(template)["motion"]["times"][1]),
                            ("late",target(template)["motion"]["times"][1]+2.)):
            key=f"{seed}_{label}"
            spec=release(template,stamp)
            plan[key]=dict(seed=seed,spec=spec)
            jobs.append((key,spec,seed,None))
    save_json(RUN/"mirror_plan.json",plan)
    save_json(RUN/"mirror.json",run_jobs(jobs,workers))
    branches(workers,mirror=True)


def control(workers):
    plans={**read(RUN/"followup_plan.json"),**read(RUN/"mirror_cuts_plan.json")}
    cases={**read(RUN/"plan.json"),**read(RUN/"boundary_plan.json"),**read(RUN/"mirror_plan.json")}
    jobs,applied=[],{}
    for name,c in plans.items():
        if c["kind"]!="mask_velocity":
            continue
        original=name.removesuffix("_mask_velocity")
        row=read(Path(c["reference"]["source"]).with_suffix(".json"))
        step=next(s for s in read(row["controller"]["trace"]) if s["time_s"]==c["start"])
        if "restart_2" not in step["evaluation_object_names"]:
            continue
        j=step["evaluation_object_names"].index("restart_2")
        change=dict(c,key=step["object_identities"][j],object="restart_2",motion_at_cut=step["motion_reliability"][j])
        key=original+"_other_velocity"
        case=cases[original]
        jobs.append((key,case["spec"],case["seed"],change))
        applied[key]=change
    save_json(RUN/"control_plan.json",applied)
    save_json(RUN/"control.json",run_jobs(jobs,workers))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("sweep","branches","boundary","replay","followup","mirror","control"))
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    {"sweep":sweep,"branches":branches,"boundary":boundary,"replay":replay,
     "followup":partial(branches,followup=True),"mirror":mirrored,"control":control}[args.stage](args.workers)

