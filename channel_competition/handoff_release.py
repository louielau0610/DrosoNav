"""Closed-loop withdrawal of the rear-boundary intervention at observable or geometric events."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from channel_competition.rear_boundary_study import (
    BoundaryNavigator, DT, EVIDENCE, REPORT as PRIOR, ROOT, WEIGHT, bio_simulation, both_walls, metrics, read, save_json)
from common.go2.completion import obstacle_tail_clearances
from common.go2.geometry import FOOTPRINT

RUN = ROOT/"results/handoff_release_01"
REPORT = EVIDENCE/"handoff_release_01.json"
PREFIXES = EVIDENCE/"handoff_release_01_prefixes.npz"
EVENTS = ("forward","opening","tail")


def physical(name, case, begin, end, run_dir=RUN):
    folder=run_dir/"episodes"/name
    folder.mkdir(parents=True,exist_ok=True)
    cache=folder/"result.json"
    if cache.exists():
        return read(cache)
    torch.set_num_threads(1)
    plan=bio_simulation.protocol("object_axis")
    plan.update(bio_checkpoint=str(WEIGHT),sampling_mode="deployment",intent_seed=case["seed"]+100,
                deadline_s=110.,align_start_after_warmup=True,stop_on_contact=True,associate_detections=True,
                remember_box_axes=True,align_first_detection_to_localization=True)
    nav=partial(BoundaryNavigator,case=dict(case,begin=begin,end=end,mode="body"))
    with patch.object(bio_simulation,"BioNavigator",nav):
        raw=bio_simulation.navigate((folder,case["spec"],case["seed"],plan,None,False))
    result=metrics(raw)
    result["two_walls_safe"]=both_walls(raw)
    save_json(cache,result)
    return result


def base_cases():
    old=read(PRIOR)
    cases={}
    for k,c in old["contexts"].items():
        if c["layout"] in ("C","D"):
            cases[k]=dict(c,hold=old["episodes"][k+"_from_reverse_body"])
    for seed in (142101,142102):
        for side in (1,-1):
            prior=old["contexts"][f"140101_{side}_B"]
            cases[f"{seed}_{side}_B"]=dict(seed=seed,side=side,layout="B",spec=prior["spec"],
                                          observed_rear_limit=prior["observed_rear_limit"])
    return cases


def first_reverse(native, spec):
    with np.load(native["source"]) as a:
        ticks=np.rint(a["time"]/DT).astype(int)
        near=np.flatnonzero(a["pose"][:,0]>=spec["objects"][0]["center"][0]-.4)
        if not len(near):
            return None
        gate=ticks[near[0]]+1
        eligible=(ticks>=gate)&((ticks-ticks[0])%5==0)&(a["command"][:,0]<-.04)
        return int(ticks[eligible][0]) if eligible.any() else None


def fresh_pair(item):
    key,c=item
    native=physical(key+"_native",c,0,0)
    reverse=first_reverse(native,c["spec"])
    if reverse is None:
        raise ValueError(f"The reference never reached the rear-boundary intervention: {key}")
    hold=physical(key+"_hold",c,reverse,5500)
    return dict(c,native=native,hold=hold,reverse=reverse)


def opening_margin(pose, spec, side):
    """Straight swept body-width band at both faces of wall 2, on the inner side."""
    wall=spec["objects"][1]
    x,y,yaw=pose.T
    cos=np.cos(yaw)
    valid=(cos>0)&(x<wall["center"][0]-wall["half_size"][0])
    along=np.where(valid,cos,1.)
    slope=side*np.sin(yaw)/along
    faces=wall["center"][0]+np.array([-1.,1.])*wall["half_size"][0]
    center=side*y[:,None]+(faces-x[:,None])*slope[:,None]
    width=FOOTPRINT[1]/along
    inner=side*wall["center"][1]-wall["half_size"][1]
    outer=spec["limits"][2] if side==1 else -spec["limits"][3]
    gap=np.minimum(inner-center.max(axis=1)-width,center.min(axis=1)-width-outer)
    return np.where(valid,gap,-np.inf)


def event_samples(c,ticks,pose,measured):
    # At decision t, pose[t-1] and the 25 preceding measured-speed samples are available.
    indices=np.flatnonzero((ticks>=c["reverse"])&((ticks-ticks[0])%5==0))
    pre=pose[indices-1]
    wall=c["spec"]["objects"][0]
    tail=obstacle_tail_clearances(pre,c["spec"]["start"],c["spec"]["goal"],np.array([wall["center"]]),
                                  np.array([wall["half_size"]]),np.array([wall.get("yaw",0.)]))[:,0]
    opening=opening_margin(pre,c["spec"],c["side"])
    forward=np.array([(ticks[i]-c["reverse"]>=25 and np.all(measured[i-25:i]>.04)) for i in indices])
    events={}
    for label,mask in zip(EVENTS,(forward,opening>0.,tail>0.),strict=True):
        found=np.flatnonzero(mask)
        events[label]=int(ticks[indices[found[0]]]) if len(found) else None
    # Keep the continuous quantities as well as their first crossings for retrospective diagnostics.
    sample=np.column_stack((ticks[indices],measured[indices-1],forward,opening,tail))
    return sample,events


def prepare(workers):
    cases=base_cases()
    fresh=[(k,c) for k,c in cases.items() if c["layout"]=="B"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (k,_),c in zip(fresh,pool.map(fresh_pair,fresh),strict=True):
            cases[k]=c
    arrays={}
    for k,c in cases.items():
        with np.load(c["hold"]["source"]) as a:
            ticks=np.rint(a["time"]/DT).astype(int)
            pose=a["pose"]
            measured=a["measured"][:,0]
            prefix=np.column_stack((ticks,pose,a["command"]))
        samples,events=event_samples(c,ticks,pose,measured)
        c["events"]=events
        with np.load(c["native"]["source"]) as a:
            n=np.rint(a["time"]/DT)
            before=n<c["reverse"]
            np.testing.assert_array_equal(prefix[prefix[:,0]<c["reverse"]],
                                          np.column_stack((n[before],a["pose"][before],a["command"][before])))
        arrays[k+"_prefix"]=prefix
        arrays[k+"_measured_forward"]=measured
        arrays[k+"_samples"]=samples
    RUN.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(PREFIXES,**arrays)
    save_json(RUN/"parents.json",cases)


def parents():
    path=RUN/"parents.json"
    return read(path) if path.exists() else read(REPORT)["parents"]


def verify():
    cases=read(REPORT)["parents"]
    with np.load(PREFIXES) as pack:
        for k,c in cases.items():
            p=pack[k+"_prefix"]
            samples,events=event_samples(c,p[:,0].astype(int),p[:,1:4],pack[k+"_measured_forward"])
            np.testing.assert_array_equal(samples,pack[k+"_samples"])
            if events!=c["events"]:
                raise ValueError(f"Archived release events differ for {k}")
    print(f"Reproduced three event schedules on each of {len(cases)} reference trajectories.")


def release_plan(cases,neighbors=False):
    schedules={}
    for k,c in cases.items():
        if neighbors:
            opening=c["events"]["opening"]
            if c["layout"] in ("B","C") and opening is not None:
                schedules[k]={"opening_early":max(c["reverse"],opening-5),"opening_late":opening+5}
            continue
        schedules[k]=dict(c["events"])
        cleared=c["hold"]["two_walls_safe"]
        # Late control: first decision after confirmed safe passage of both walls.
        schedules[k]["both_walls"]=None if cleared is None else 2+5*((round(cleared/DT)-2+4)//5)
        # Match durations by seed and mirror, allowing paired comparisons only if both events occurred.
        mate=cases[f'{c["seed"]}_{-c["side"]}_{c["layout"]}']
        for event in ("opening","tail"):
            if c["events"][event] is not None and mate["events"][event] is not None:
                schedules[k]["mirror_"+event]=c["reverse"]+mate["events"][event]-mate["reverse"]
    return schedules


def branch(job):
    key,c,end=job
    name=f"{key}_at_{end}"
    result=physical(name,c,c["reverse"],end)
    with np.load(result["source"]) as a,np.load(PREFIXES) as pack:
        ticks=np.rint(a["time"]/DT).astype(int)
        before=ticks<end
        prefix=pack[key+"_prefix"]
        np.testing.assert_array_equal(np.column_stack((ticks[before],a["pose"][before],a["command"][before])),
                                      prefix[prefix[:,0]<end])
        indices=np.flatnonzero(ticks==end)
        if not len(indices):
            raise ValueError("Release scheduled outside the physical episode")
        i=indices[0]
        result["prefix_ticks"]=int(before.sum())
        result["release_tick"]=end
        result["native_command_at_release"]=a["command"][i].tolist()
        result["supported_command_at_release"]=prefix[prefix[:,0]==end,4:][0].tolist()
        after=(ticks>=end)&(ticks<end+150)
        neg=ticks[after & (a["command"][:,0]<-.04)]
        result["next_reverse_within_3s"]=float((neg[0]-end)*DT) if len(neg) else None
    return name,result


def batch(workers,only=None,neighbors=False):
    cases=parents()
    schedules=release_plan(cases,neighbors)
    if only:
        choices={k+"_"+event:(k,cases[k],end) for k,events in schedules.items() for event,end in events.items()}
        job=choices[only]
        if job[2] is None:
            print("Event did not occur; this condition follows its sustained reference.")
        else:
            print(branch(job)[1])
        return
    jobs=[]
    for k,events in schedules.items():
        jobs.extend((k,cases[k],end) for end in sorted({t for t in events.values() if t is not None}))
    path=RUN/("neighbors.json" if neighbors else "branches.json")
    rows=read(path) if path.exists() else {}
    jobs=[(k,c,end) for k,c,end in jobs if f"{k}_at_{end}" not in rows]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows.update(pool.map(branch,jobs))
    save_json(path,rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run","neighbors","verify"))
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--case",help="One parent and event, for example 140101_1_C_opening")
    args=parser.parse_args()
    if args.stage=="prepare":
        prepare(args.workers)
    elif args.stage=="verify":
        verify()
    else:
        batch(args.workers,args.case,args.stage=="neighbors")
