"""Factor the first motor commands after rear-boundary release on a common physical prefix."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from channel_competition.handoff_release import (
    BoundaryNavigator, DT, EVIDENCE, REPORT as PREVIOUS, ROOT, WEIGHT, bio_simulation,
    both_walls, metrics, read, save_json)

RUN = ROOT/"results/opening_motor_01"
REPORT = EVIDENCE/"opening_motor_01.json"
INPUTS = EVIDENCE/"opening_motor_01_refs.npz"
PATHS = EVIDENCE/"opening_motor_01_paths.npz"
FOCAL = ("140102_1_C","140101_1_C")


def prepare():
    prior=read(PREVIOUS)
    refs={}
    packets={}
    for key,c in prior["parents"].items():
        if c["layout"] not in ("C","B"):
            continue
        opening=c["events"]["opening"]
        released=prior["branches"][prior["events"][key]["opening"]["episode"]]
        late=prior["branches"][prior["events"][key]["opening_late"]["episode"]]
        refs[key]=dict(seed=c["seed"],side=c["side"],spec=c["spec"],layout=c["layout"],reverse=c["reverse"],
                       observed_rear_limit=c["observed_rear_limit"],opening=opening,
                       release=released,hold=c["hold"],late_5=late)
        for name,row in (("hold",c["hold"]),("release",released)):
            with np.load(row["source"]) as a:
                packets[key+"_"+name]=np.column_stack((np.rint(a["time"]/DT),a["pose"],a["command"]))
        hp,rp=(packets[key+"_"+p] for p in ("hold","release"))
        np.testing.assert_array_equal(hp[hp[:,0]<opening],rp[rp[:,0]<opening])
    RUN.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(INPUTS,**packets)
    save_json(RUN/"references.json",refs)


def references():
    p=RUN/"references.json"
    return read(p) if p.exists() else read(REPORT)["references"]


def jobs(refs):
    plan={}
    with np.load(INPUTS) as pack:
        for k in (*FOCAL,*(k for k in refs if k not in FOCAL)):
            c=refs[k]
            opening=c["opening"]
            released=pack[k+"_release"]
            i=int(np.searchsorted(released[:,0],opening))
            for n in ((50,25,5,100) if k in FOCAL else (50,)):
                variants=["HR","RH","HH","no_reverse","late"]
                if k in FOCAL and n==50:
                    variants.append("RR")
                if k in FOCAL and n in (25,50):
                    variants+=["XR","RX","XX"]
                for mode in variants:
                    item=dict(context=k,mode=mode,ticks=n)
                    if "X" in mode:
                        item["other"]=next(s for s in FOCAL if s!=k)
                    if mode=="late" and n==5:
                        item["reuse"]="late_5"
                    if mode=="no_reverse" and not (released[i:i+n,4]<0.).any():
                        item["reuse"]="release"
                    plan[f"{k}_{n}_{mode}"]=item
    return plan


def commands(pack,refs,j):
    k=j["context"]
    n=j["ticks"]
    mode=j["mode"]
    def segment(key,source):
        a=pack[key+"_"+source]
        start=int(np.searchsorted(a[:,0],refs[key]["opening"]))
        return a[start:start+n,4:].astype(np.float32)
    r=segment(k,"release")
    if mode=="late":
        return None
    if mode in ("omit_first_bout","omit_later_bouts"):
        negative=r[:,0]<0.
        starts=negative & ~np.r_[False,negative[:-1]]
        bout=np.cumsum(starts)
        selected=negative & ((bout==1) if mode=="omit_first_bout" else (bout>1))
        r[selected,0]=0.
        return r
    if mode=="no_reverse":
        r[:,0]=r[:,0].clip(min=0.)
        return r
    sources={"R":r,"H":segment(k,"hold")}
    if "X" in mode:
        sources["X"]=segment(j["other"],"release")
    return np.column_stack((sources[mode[0]][:,0],sources[mode[1]][:,1]))


def state_jobs(refs):
    plan={}
    for k in refs:
        parts=("population","intent","both") if k in FOCAL else ("population","intent")
        for part in parts:
            plan[f"{k}_50_state_{part}"]=dict(context=k,mode="HH",ticks=50,state_part=part)
    return plan


def bout_jobs(refs):
    plan={}
    with np.load(INPUTS) as pack:
        for k,c in refs.items():
            a=pack[k+"_release"]
            v=a[(a[:,0]>=c["opening"]) & (a[:,0]<c["opening"]+50),4]
            negative=v<0.
            if np.count_nonzero(negative & ~np.r_[False,negative[:-1]])>1:
                for mode in ("omit_first_bout","omit_later_bouts"):
                    plan[f"{k}_50_{mode}"]=dict(context=k,mode=mode,ticks=50)
    return plan


def carry_from_late(context,part):
    donor=context+"_50_late"
    path=RUN/"episodes"/donor/"join.npz"
    indices={"population":(0,1,2),"intent":(3,),"both":(0,1,2,3)}[part]
    with np.load(path if path.exists() else PATHS) as a:
        prefix="" if path.exists() else donor+"__"
        return {i:torch.from_numpy(a[prefix+f"state_{i}"]) for i in indices}


class MotorNavigator(BoundaryNavigator):
    def __init__(self,*args,case,opening,stop,donation,snapshot,carry,**kwargs):
        super().__init__(*args,case=case,**kwargs)
        self.opening,self.stop=opening,stop
        self.donation,self.snapshot=donation,snapshot
        self.carry=carry

    def observation(self,*args):
        obs=super().observation(*args)
        if self.tick==self.stop and self.snapshot is not None:
            self.snapshot["ego"]=obs[0].detach().cpu().numpy().copy()
            self.snapshot["boxes"]=obs[1].detach().cpu().numpy().copy()
        return obs

    def command(self,pose,twist,variance,tracks,step):
        if step==self.stop and self.carry is not None:
            self.state=tuple(self.carry.get(i,s) for i,s in enumerate(self.state))
        if step==self.stop and self.snapshot is not None:
            self.snapshot.update({f"state_{i}":s.detach().cpu().numpy().copy() for i,s in enumerate(self.state)})
            self.snapshot["rng"]=self.intent_generator.get_state().numpy().copy()
        proposed=super().command(pose,twist,variance,tracks,step)
        if self.donation is None or not self.opening<=step<self.stop:
            return proposed
        applied=self.donation[step-self.opening].copy()
        self.previous=applied
        if self.last_step==step:
            self.trace[-1].update(command=applied.tolist(),proposed=proposed.tolist())
        return applied


def simulate(item):
    name,j=item
    out=RUN/"episodes"/name
    out.mkdir(parents=True,exist_ok=True)
    path=out/"result.json"
    if path.exists():
        return read(path)
    refs=references()
    k=j["context"]
    c=refs[k]
    opening=c["opening"]
    stop=opening+j["ticks"]
    mode=j["mode"]
    sensor_end=stop if mode=="late" else opening
    carry=carry_from_late(k,j["state_part"]) if "state_part" in j else None
    snapshot={} if mode in ("HH","late") and carry is None else None
    with np.load(INPUTS) as pack:
        donation=commands(pack,refs,j)
        released=pack[k+"_release"]
        held=pack[k+"_hold"]
    torch.set_num_threads(1)
    plan=bio_simulation.protocol("object_axis")
    plan.update(bio_checkpoint=str(WEIGHT),sampling_mode="deployment",intent_seed=c["seed"]+100,
                deadline_s=110.,align_start_after_warmup=True,stop_on_contact=True,associate_detections=True,
                remember_box_axes=True,align_first_detection_to_localization=True)
    nav=partial(MotorNavigator,case=dict(c,begin=c["reverse"],end=sensor_end,mode="body"),opening=opening,
                stop=stop,donation=donation,snapshot=snapshot,carry=carry)
    with patch.object(bio_simulation,"BioNavigator",nav):
        raw=bio_simulation.navigate((out,c["spec"],c["seed"],plan,None,False))
    row=metrics(raw)
    row["two_walls_safe"]=both_walls(raw)
    with np.load(row["source"]) as a:
        tick=np.rint(a["time"]/DT).astype(int)
        actual=np.column_stack((tick,a["pose"],a["command"]))
        before=tick<opening
        np.testing.assert_array_equal(actual[before],released[released[:,0]<opening])
        row["matched_prefix_ticks"]=int(before.sum())
        applied=(tick>=opening)&(tick<stop)
        if donation is not None:
            np.testing.assert_array_equal(a["command"][applied],donation[tick[applied]-opening])
        row["replayed_ticks"]=int(applied.sum()) if donation is not None else 0
        if mode in ("HH","late"):
            np.testing.assert_array_equal(actual[tick<stop],held[held[:,0]<stop])
        if mode=="RR":
            np.testing.assert_array_equal(actual,released)
        if snapshot is not None:
            np.savez_compressed(out/"join.npz",**snapshot)
        start=int(np.searchsorted(tick,opening))
        for seconds in (1,2):
            end=start+round(seconds/DT)
            if end<=len(tick):
                pose=a["pose"]
                delta=pose[end-1,:2]-pose[start-1,:2]
                yaw=np.unwrap(pose[start-1:end,2])
                row[f"motion_{seconds}s"]=dict(along_m=float(delta[0]),toward_opening_m=float(-c["side"]*delta[1]),
                    turn_to_opening_rad=float(-c["side"]*(yaw[-1]-yaw[0])),
                    reverse_s=float((a["command"][start:end,0]<-.04).sum()*DT))
        row["first_free_command"]=a["command"][np.searchsorted(tick,stop)].tolist() if tick[-1]>=stop else None
    save_json(path,row)
    return row


def batch(workers,only,stage):
    refs=references()
    plan={"run":jobs,"states":state_jobs,"bouts":bout_jobs}[stage](refs)
    if only:
        j=plan[only]
        print(refs[j["context"]][j["reuse"]] if "reuse" in j else simulate((only,j)))
        return
    pending=[(name,j) for name,j in plan.items() if "reuse" not in j]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=dict(zip((name for name,_ in pending),pool.map(simulate,pending),strict=True))
    save_json(RUN/("episodes.json" if stage=="run" else stage+".json"),rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run","states","bouts"))
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--case")
    args=parser.parse_args()
    if args.stage=="prepare":
        prepare()
    else:
        batch(args.workers,args.case,args.stage)
