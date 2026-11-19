"""Paired investigations of the failure families exposed during v37 development."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from channel_competition import complex_scene_experiment, five_method_comparison
from channel_competition.encounter_order import BioNavigator, EVIDENCE, ROOT, WEIGHT, bio_simulation, compare_prefix, read, release, save_json, target
from channel_competition.encounter_visibility import TargetGap, center_order, new_schedule
from channel_competition.exploration import exploration_cases
from common.go2.dynamic_sensing import ObstacleDetections
from common.go2.detection_association import DetectionAssociation
from common.go2.localization import DT

RUN=ROOT/"results/frozen_failure_study_01"
SEEDS=(138101,138102,138103)


def archive(name):
    return read(EVIDENCE/(name+"_01.json"))


def physical_prefix(row,c,end_s):
    source=Path(c["parent"])
    if source.is_file():
        return compare_prefix(row,dict(source=source),end_s)
    evidence=archive("frozen_failure_study")
    index=evidence["archived_prefixes"][source.as_posix()]
    with np.load(evidence["prefix_file"]) as archive_data,np.load(row["source"]) as data:
        ref=archive_data[index]
        ref=ref[ref[:,0]<end_s]
        mask=data["time"]<end_s
        np.testing.assert_array_equal(np.column_stack((data["time"][mask],data["pose"][mask],
                                                       data["command"][mask])),ref)
    return dict(end_exclusive_s=end_s,identical_commands_and_poses=True,ticks=len(ref))


def native_cases():
    panel=archive("frozen_comparison")["protocol"]
    recovery=archive("passage_recovery")
    base=panel["conditions"]["restart"][0]["spec"]
    cases={}
    for s in SEEDS:
        for shift in (-.35,.35):
            for onset in (20.1,21.3):
                for speed in (.35,.6,.9):
                    spec=new_schedule(base,onset,speed)
                    target(spec)["center"][0]+=shift
                    cases[f"cross_{s}_{shift}_{onset}_{speed}"]=dict(group="new_crossing",spec=spec,seed=s,
                        intent=s+100,onset=onset,speed=speed,shift=shift)
    for k in ("fresh_longer_wall_left","prev_long_wall","last_long_wall"):
        ref=recovery["selection_panel"][k]
        detail=read(Path(ref["source"]).with_suffix(".json"))
        spec=detail["spec"]
        if "wall" in k:
            for label in ("short_wall","late_target","both"):
                mod=deepcopy(spec)
                if label in ("short_wall","both"):
                    short=next(o for o in panel["conditions"]["restart"][0]["spec"]["objects"] if o["name"]=="wall_5")
                    wall=next(o for o in mod["objects"] if o["name"]=="wall_5")
                    wall.update(center=short["center"],half_size=short["half_size"])
                if label in ("late_target","both"):
                    mod=release(mod,105.)
                cases[k+"_"+label]=dict(group="wall_target",spec=mod,seed=ref["seed"],intent=ref["intent_seed"],
                                       contrast=label,parent=ref["source"])
    wall_refs={k:panel["conditions"][k] for k in ("four_a","four_b","far")}
    wall_refs.update({k:panel["extension_conditions"][k] for k in ("spacing_0","spacing_1")})
    for k,(case,intent) in wall_refs.items():
        for label in ("intent","detector","both"):
            # Hold initial body, localization and every other random stream fixed.
            cases[k+"_"+label]=dict(group="static_stream",spec=case["spec"],seed=case["seed"],
                intent=intent+1 if label!="detector" else intent,
                detector_seed=case["seed"]+1 if label!="intent" else case["seed"],reference=k,contrast=label)
    for case in exploration_cases():
        sp=case["spec"]
        if sp["variant"]<=2:
            s=138201+sp["variant"]
            cases[sp["name"]]=dict(group="legacy_layout",spec=sp,seed=s,intent=s+100)
    for case in complex_scene_experiment.cases()+five_method_comparison.cases():
        sp=case["spec"]
        s=138211
        cases[sp["name"]]=dict(group="complex_layout",spec=sp,seed=s,intent=s+100)
    return cases


class ObservationProbe(BioNavigator):
    def __init__(self,*args,case,log,**kwargs):
        super().__init__(*args,**kwargs)
        self.case=case
        self.probes=log

    def observation(self,pose,twist,variance,tracks,step):
        ego,boxes=super().observation(pose,twist,variance,tracks,step)
        c=self.case
        if not c["ticks"][0]<=step<c["ticks"][1]:
            return ego,boxes
        if c["probe"]=="release_intent":
            st=list(self.state)
            st[3]=torch.zeros_like(st[3])
            self.state=tuple(st)
            self.probes.append(step)
            return ego,boxes
        if c["key"] not in self.slot_identities:
            return ego,boxes
        j=self.slot_identities.index(c["key"])
        kind=c["probe"]
        if kind=="reset_approach":
            st=list(self.state)
            st[5]=st[5].masked_fill(st[4]==c["key"],0.)
            self.state=tuple(st)
        else:
            boxes=boxes.clone()
            box=boxes[0,j]
            offset=(1.2/4.)*box[2:4]*(2.*box[5])
            if kind=="no_projection":
                box[:2]-=offset
            elif kind=="position_only":
                box[:2]+=offset
                box[2:4]=0.
            elif kind=="hide_stale":
                box.zero_()
        self.probes.append(step)
        return ego,boxes


class WallInputProbe(BioNavigator):
    def __init__(self,*args,names,targets,changed,restore_s,**kwargs):
        super().__init__(*args,**kwargs)
        self.names,self.targets,self.changed=names,targets,changed
        self.restore_s=restore_s

    def observation(self,pose,twist,variance,tracks,step):
        ego,boxes=super().observation(pose,twist,variance,tracks,step)
        if step*DT<self.restore_s:
            slots=[j for j,key in enumerate(self.slot_identities) if self.names.get(key) in self.targets]
            if slots:
                boxes=boxes.clone()
                boxes[:,slots]=0.
                self.changed.append([step,[self.slot_identities[j] for j in slots]])
        return ego,boxes


def metrics(raw):
    with np.load(raw["source"]) as a:
        cmd=a["command"]
        pose=a["pose"]
        course=bio_simulation.DynamicCourse(raw["spec"])
        direction=course.goal[:2]-course.start[:2]
        pos=pose[:,:2]@(direction/np.linalg.norm(direction))
        signs=np.sign(cmd[:,1][np.abs(cmd[:,1])>.1])
        tail=a["time"]>=raw["elapsed_s"]-1.
        body=a["true_twist"][:,0]
        return dict(safe=raw["safe_completed"],time_s=raw["elapsed_s"],contact=raw["contact_events"][:1],
                    boundary=raw["footprint_boundary_violation"],tilt=raw["tilt_violation"],
                    source=Path(raw["source"]).as_posix(),passages=raw["true_object_passages"],
                    reentries=sum(o["reentries"] for o in raw["true_object_passages"].values()),
                    low_progress_s=float(DT*np.sum(pos[50:]-pos[:-50]<.06)),
                    reverse_s=float(DT*np.sum(cmd[:,0]<-.04)),turn_reversals=int(np.count_nonzero(np.diff(signs))),
                    heading_rmse_rad=raw["heading_rmse_rad"],min_boundary_m=raw["min_footprint_boundary_gap_m"],
                    clearance_warning=raw["clearance_margin_warning"],end_forward_mps=float(body[tail].mean()),
                    end_command_mps=float(cmd[tail,0].mean()),actual_path_m=raw["path_length_m"])


def simulate(job):
    name,c=job
    folder=RUN/"episodes"/name
    folder.mkdir(exist_ok=True,parents=True)
    out=folder/"metrics.json"
    if out.is_file():
        return read(out)
    torch.set_num_threads(1)
    plan=bio_simulation.protocol("object_axis")
    plan.update(bio_checkpoint=str(WEIGHT),sampling_mode="deployment",intent_seed=c["intent"],deadline_s=c.get("deadline",110.),
                align_start_after_warmup=True,stop_on_contact=True,associate_detections=True,remember_box_axes=True)
    gap=dict(removed=[],active=False,restored_tick=None)
    def detector(seed):
        if "window" in c:
            return TargetGap(seed,window=c["window"],log=gap)
        if "axis_noise" in c:
            return AxisNoise(seed,c["axis_noise"])
        return ObstacleDetections(c.get("detector_seed",seed),delay=c.get("delay",4))
    applied=[]
    masked=[]
    nav=partial(ObservationProbe,case=c,log=applied) if "probe" in c else BioNavigator
    with ExitStack() as stack:
        stack.enter_context(patch.object(bio_simulation,"ObstacleDetections",detector))
        if "hide_walls" in c:
            names={}
            associate=DetectionAssociation.update
            def with_labels(association,frames,tracks,history):
                identified=associate(association,frames,tracks,history)
                for frame,result in zip(frames,identified,strict=True):
                    for obs,box in zip(frame["detections"],result["detections"],strict=True):
                        names[box["identity"]]=obs["identity"]
                return identified
            stack.enter_context(patch.object(DetectionAssociation,"update",with_labels))
            nav=partial(WallInputProbe,names=names,targets=c["hide_walls"],changed=masked,restore_s=c.get("restore_s",8.))
        stack.enter_context(patch.object(bio_simulation,"BioNavigator",nav))
        if "body_seed" in c:
            prepare=bio_simulation.Go2Base.prepare
            def changed_initialization(body,seed,start_pose,align_after_warmup):
                return prepare(body,c["body_seed"],start_pose,align_after_warmup)
            stack.enter_context(patch.object(bio_simulation.Go2Base,"prepare",changed_initialization))
        raw=bio_simulation.navigate((folder,c["spec"],c["seed"],plan,None,False))
    result=metrics(raw)
    if "hide_walls" in c:
        result["masked_updates"]=masked
        result["prefix"]=physical_prefix(result,c,masked[0][0]*DT if masked else min(result["time_s"],110.))
    if c["group"] in ("new_crossing","center_control","yield_window","matched_gap","matched_memory"):
        result["crossing"]=center_order(raw)
    if c["group"]=="long_deadline":
        result["prefix"]=physical_prefix(result,c,110.)
    if c["group"]=="matched_gap":
        result["gap"]=gap
        if gap["removed"]:
            result["prefix"]=physical_prefix(result,c,gap["removed"][0][1]*DT)
    if "ticks" in c:
        result["prefix"]=physical_prefix(result,c,c["ticks"][0]*DT)
        result.update(applied_ticks=applied,gap=gap)
        trace=read(raw["controller"]["trace"])
        by_tick={round(s["time_s"]/DT):s for s in trace}
        for t in applied if "key" in c else []:
            s=by_tick[t]
            if s["evaluation_object_names"][s["object_identities"].index(c["key"])]!="restart_3":
                raise ValueError("Anonymous key no longer represents the selected target")
    save_json(out,result)
    return result


class AxisNoise(ObstacleDetections):
    def __init__(self,seed,sigma):
        super().__init__(seed)
        self.axis_rng=np.random.default_rng(seed+74)
        self.sigma=sigma

    def sample(self,*args):
        frames=super().sample(*args)
        for frame in frames:
            for box in frame["detections"]:
                box["relative_yaw"]+=self.axis_rng.normal(0.,self.sigma)
        return frames


def controls():
    frozen=archive("frozen_comparison")
    panel=frozen["protocol"]["conditions"]
    cases={}
    for k in ("four_a","four_b","far","spacing_0","spacing_1"):
        extension=k.startswith("spacing")
        item=(frozen["extension"] if extension else frozen["episodes"])["v37"][k]
        case,intent=(frozen["protocol"]["extension_conditions"] if extension else panel)[k]
        raw=read(Path(item["source"]).with_suffix(".json"))
        passed=raw["true_object_passages"]["wall_1"]["first_tail_clear_s"]
        with np.load(item["source"]) as a:
            # Intervention timing from native prefixes only, one before the first wall and one
            # after its tail clearance (or at the closest first forward approach, if never cleared).
            wall_x=case["spec"]["objects"][0]["center"][0]
            near=np.flatnonzero(a["pose"][:,0]>=wall_x-.8)
            tick=round(a["time"][near[0]]/DT) if len(near) else round(a["time"][a["pose"][:,0].argmax()]/DT)
        for label,first in (("approach",tick+1),("exit",round(passed/DT) if passed else None)):
            if first is not None:
                cases[k+"_release_"+label]=dict(group="wall_intent",spec=case["spec"],seed=case["seed"],
                    intent=intent,reference=k,parent=item["source"],probe="release_intent",ticks=[first,first+40])
    for k in ("four_a","four_b","far","eight","restart","long_wall","cross_left"):
        case,intent=panel[k]
        for label,change in (("delay",dict(delay=9)),("axis_noise",dict(axis_noise=float(np.deg2rad(3))))):
            cases[k+"_"+label]=dict(group="sensing",spec=case["spec"],seed=case["seed"],intent=intent,
                                    reference=k,contrast=label,**change)
    thin=read(ROOT/"results/adaptive_wall_v3/bio_direct_goal_with_thin_wall_s86100.json")["spec"]
    older=read(EVIDENCE/"turning_bugfix_01_cases.json")
    for sp in [thin]+[c["spec"] for c in older if c["spec"]["pattern"] in ("walled_3","deep_6")]:
        for label in (("original","room","goal_and_room") if sp["pattern"]!="deep_6" else ("original",)):
            spec=deepcopy(sp)
            if label!="original":
                spec["limits"][1]+=2.
            if label=="goal_and_room":
                spec["goal"][0]+=2.
            cases[sp["name"]+"_"+label]=dict(group="exit_geometry",spec=spec,seed=138212,intent=138312,contrast=label)
    for c in read(EVIDENCE/"adaptive_navigation_01_cases.json"):
        if c["spec"]["name"] in ("reviewed_success_case","frozen_independent"):
            cases[c["spec"]["name"]]=dict(group="legacy_caps",**c,intent=c["seed"]+100)
    return cases


def matched_controls():
    frozen=archive("frozen_comparison")
    known=archive("passage_recovery")["selection_panel"]
    cases={}
    sources={k:v for k,v in frozen["episodes"]["v37"].items() if k in ("four_a","four_b","far")}
    sources.update({k:v for k,v in frozen["extension"]["v37"].items() if k.startswith("spacing")})
    for k,v in {**sources,**{k:known[k] for k in ("last_four_a","last_far_entry")}}.items():
        raw=read(Path(v["source"]).with_suffix(".json"))
        intent=v.get("intent_seed",raw["seed"]+100)
        if k in sources:
            panel=frozen["protocol"]["extension_conditions" if k.startswith("spacing") else "conditions"]
            intent=panel[k][1]
        base=dict(spec=raw["spec"],seed=raw["seed"],intent=intent,reference=k,parent=v["source"])
        if k in sources:
            cases[k+"_body"]=dict(base,group="body_seed",body_seed=raw["seed"]+1)
        if not v["safe"]:
            cases[k+"_long"]=dict(base,group="long_deadline",deadline=180.)
    spec=frozen["protocol"]["conditions"]["restart"][0]["spec"]
    for s in SEEDS:
        for onset in (20.1,21.3):
            for speed in (.35,.6,.9):
                cases[f"cross_{s}_0.0_{onset}_{speed}"]=dict(group="center_control",
                    spec=new_schedule(spec,onset,speed),seed=s,intent=s+100,shift=0.,onset=onset,speed=speed)
    return cases


def legacy_interactions():
    plan=read(RUN/"survey_plan.json")
    cases={}
    for k,c in plan.items():
        if c["group"] not in ("legacy_layout","complex_layout"):
            continue
        row=read(RUN/"episodes"/k/"metrics.json")
        if row["safe"]:
            continue
        spec=c["spec"]
        if k.startswith("five_mixed_normal"):
            shifted=plan[k.replace("normal","phase_plus2")]["spec"]
            alternatives={o["name"]:o for o in shifted["objects"]}
            for mode in ("target_phase","others_phase"):
                q=deepcopy(spec)
                for j,o in enumerate(q["objects"]):
                    if "motion" in o and (o["name"]=="crossing_2")==(mode=="target_phase"):
                        q["objects"][j]=alternatives[o["name"]]
                cases[k+"_"+mode]=dict(c,group="layout_interaction",reference=k,contrast=mode,spec=q)
        elif spec["pattern"] in ("narrow_passage","corridor_crossing"):
            q=deepcopy(spec)
            left,right=sorted(q["objects"][:2],key=lambda o:o["center"][1])
            left["center"][1]-=.20
            right["center"][1]+=.20
            cases[k+"_wider"]=dict(c,group="layout_interaction",reference=k,contrast="wider",spec=q)
        elif row["contact"]:
            hit=set(row["contact"][0]["pair"])
            if not any(o["name"] in hit and "motion" in o for o in spec["objects"]):
                continue
            for mode in ("target_still","others_still"):
                q=deepcopy(spec)
                for o in q["objects"]:
                    if "motion" in o and (o["name"] in hit)==(mode=="target_still"):
                        o.pop("motion")
                cases[k+"_"+mode]=dict(c,group="layout_interaction",reference=k,contrast=mode,spec=q)
    return cases


def matched_memory(stage):
    cases={}
    for seed in SEEDS:
        for shift in (-.35,0.,.35):
            name=f"cross_{seed}_{shift}_21.3_0.35"
            plan="matched_controls" if shift==0. else "survey"
            c=read(RUN/(plan+"_plan.json"))[name]
            orig=read(RUN/"episodes"/name/"metrics.json")
            # Same 22.00--22.80 s acquisition window as the earlier slowing-target failures.
            gap=dict(c,group="matched_gap",reference=name,parent=orig["source"],window=[1100,1140])
            if stage=="matched_gaps":
                cases[name+"_eight_frames"]=gap
                continue
            ref_name=name+"_eight_frames"
            ref=read(RUN/"episodes"/ref_name/"metrics.json")
            timing=ref["gap"]
            if not timing["removed"] or timing["restored_tick"] is None:
                continue
            ticks=[timing["removed"][0][1],timing["restored_tick"]]
            for view,base,recipient,row in (("full",c,name,orig),("gap",gap,ref_name,ref)):
                tr=read(read(Path(row["source"]).with_suffix(".json"))["controller"]["trace"])
                dec=next(s for s in tr if round(s["time_s"]/DT)>=ticks[0])
                if "restart_3" not in dec["evaluation_object_names"]:
                    continue
                key=dec["object_identities"][dec["evaluation_object_names"].index("restart_3")]
                cases[name+"_matched_reset_"+view]=dict(base,group="matched_memory",reference=recipient,
                    parent=row["source"],key=key,ticks=ticks,probe="reset_approach",view=view)
    return cases


def entry_geometry():
    panel=archive("frozen_comparison")["protocol"]["conditions"]
    near=panel["four_a"][0]["spec"]
    far=panel["far"][0]["spec"]
    cases={}
    for seed in (130201,127702,130202):
        for mode in ("near","far","near_walls_far_goal_bounds","far_walls_near_goal_bounds",
                     "first_near","later_near","single_far_wall"):
            spec=deepcopy(near if mode in ("near","far_walls_near_goal_bounds") else far)
            if mode=="near_walls_far_goal_bounds":
                spec["objects"]=near["objects"]
            elif mode=="far_walls_near_goal_bounds":
                spec["objects"]=far["objects"]
            elif mode=="first_near":
                spec["objects"][0]=near["objects"][0]
            elif mode=="later_near":
                spec["objects"][1:]=near["objects"][1:]
            elif mode=="single_far_wall":
                spec["objects"]=spec["objects"][:1]
            # Exact original four-wall runs are already archived on these particular streams.
            previous=archive("passage_recovery")["selection_panel"] if mode in ("near","far") else {}
            candidates=[v for v in previous.values() if v["seed"]==seed and v["intent_seed"]==seed+100]
            if mode in ("near","far") and (any(read(Path(v["source"]).with_suffix(".json"))["spec"]==spec for v in candidates)
                    or any(c["seed"]==seed and c["spec"]==spec and intent==seed+100 for c,intent in panel.values())):
                continue
            cases[f"entry_{seed}_{mode}"]=dict(group="entry_geometry",spec=spec,seed=seed,intent=seed+100,contrast=mode)
    controls=read(RUN/"controls_plan.json")
    thin=controls["goal_with_thin_wall_goal_and_room"]
    for side in (-.30,.30):
        sp=deepcopy(thin["spec"])
        sp["objects"][0]["center"][1]+=side
        cases[f"thin_{side}"]=dict(thin,group="exit_followup",spec=sp,contrast="lateral_offset")
    for k in ("frozen_independent","reviewed_success_case"):
        c=controls[k]
        spec=deepcopy(c["spec"])
        course=bio_simulation.DynamicCourse(spec)
        spec["limits"]=list(course.limits)
        spec["limits"][1]+=2.
        spec["goal"]=course.goal.tolist()
        spec["goal"][0]+=2.
        cases[k+"_room_goal"]=dict(c,group="exit_followup",spec=spec,contrast="goal_and_room")
    return cases


def wall_inputs():
    refs=archive("passage_recovery")["selection_panel"]
    fresh=archive("frozen_comparison")["episodes"]["v37"]
    rows={130201:fresh["far"],127702:refs["last_far_entry"],
          130202:read(RUN/"episodes/entry_130202_far/metrics.json")}
    cases={}
    for seed,r in rows.items():
        spec=read(Path(r["source"]).with_suffix(".json"))["spec"]
        for label,walls in (("second",["wall_2"]),("later",["wall_3","wall_4"]),("all_later",["wall_2","wall_3","wall_4"])):
            cases[f"far_{seed}_hide_{label}"]=dict(group="wall_input",spec=spec,seed=seed,intent=seed+100,
                parent=r["source"],hide_walls=walls,contrast=label)
    return cases


def wall_return():
    cases={}
    for name,c in read(RUN/"wall_inputs_plan.json").items():
        if c["contrast"]=="second":
            for t in (2.,4.,5.5):
                cases[name+f"_until_{t}"]=dict(c,group="wall_return",restore_s=t)
    return cases


def branches():
    native=read(RUN/"survey.json")
    specs=read(RUN/"survey_plan.json")
    cases={}
    for name,r in native.items():
        c=specs[name]
        if c["group"]!="new_crossing" or c["onset"]!=21.3:
            continue
        tr=read(read(Path(r["source"]).with_suffix(".json"))["controller"]["trace"])
        for window,offset in (("early",.7),("later",1.5)):
            first=round((c["onset"]+offset)/DT)
            observed=next((s for s in tr if first<=round(s["time_s"]/DT)<first+5),None)
            if observed is None or "restart_3" not in observed["evaluation_object_names"]:
                continue
            key=observed["object_identities"][observed["evaluation_object_names"].index("restart_3")]
            cases[name+"_"+window]=dict(c,group="yield_window",reference=name,parent=r["source"],key=key,
                probe="reset_approach",ticks=[first,first+40],timing=window)
    previous=archive("encounter_visibility")
    for seed in previous["seeds"]:
        for speed in ("slow","steady","fast"):
            name=f"{seed}_edge_{speed}_during"
            ref=previous["episodes"][name]
            c=previous["conditions"][name]
            lo=ref["gap"]["removed"][0][1]
            hi=ref["gap"]["restored_tick"]
            key=ref["target_samples"][0]["key"]
            base=dict(group="lost_track",spec=previous["courses"][c["course"]],seed=seed,intent=seed+100,
                      parent=ref["source"],reference=name,key=key,window=c["window"])
            for kind in ("position_only","no_projection"):
                cases[name+"_"+kind]=dict(base,probe=kind,ticks=[lo,hi])
            boxes=ref["after_detections_return"]["reported_tracks"]
            if len(boxes)>1 and any(b["key"]==key for b in boxes):
                cases[name+"_hide_stale"]=dict(base,probe="hide_stale",ticks=[hi,hi+40])
    return cases


def batch(stage,cases,workers):
    RUN.mkdir(parents=True,exist_ok=True)
    save_json(RUN/(stage+"_plan.json"),cases)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=dict(zip(cases,pool.map(simulate,cases.items()),strict=True))
    save_json(RUN/(stage+".json"),rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["survey","branches","controls","matched_controls","legacy_interactions",
                                        "matched_gaps","matched_resets","entry_geometry","wall_inputs","wall_return"])
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--archived",action="store_true",help="Use the published geometry, seeds and intervention plan.")
    parser.add_argument("--case",help="Run a single archived or prepared condition without replacing stage summaries.")
    args=parser.parse_args()
    other={"survey":native_cases,"branches":branches,"controls":controls,
           "matched_controls":matched_controls,"legacy_interactions":legacy_interactions,"entry_geometry":entry_geometry,
           "wall_inputs":wall_inputs,"wall_return":wall_return}
    if args.archived:
        evidence=archive("frozen_failure_study")
        cases={k:dict(c,spec=evidence["courses"][c["course"]]) for k,c in evidence["conditions"].items()
               if c["stage"]==args.stage}
    else:
        cases=other[args.stage]() if args.stage in other else matched_memory(args.stage)
    if args.case:
        simulate((args.case,cases[args.case]))
    else:
        batch(args.stage,cases,args.workers)

