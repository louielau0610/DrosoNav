"""Continuous causal recruitment in the existing S/P action domain."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .e3_adaptation import make_actor
from .e3_identifier import ExcitationMatchedCalibratedTracker
from .e4_probe import E2,E3,CALIBRATION
from .e4_world import TransientFaultPlant,demand,scheduled_faults,settle,advance,state_record
from .e5_recruitment import worlds,coordinated_offsets,feature_set


class RecruitmentPolicy:
    """Reconsider bounded recruitment every 100ms; observe/record actual own output every 20ms."""
    def __init__(self,method,seed,model_root=None,scale=1.):
        self.method,self.seed,self.scale=method,seed,scale
        self.feature_method=method.removesuffix("_axis")
        self.base_seed=3301+(seed-3501)%5
        source={"ff":"functional_ff_adapted","pooled":"functional_pooled_adapted",
                "ter":"ter_original_adapted","teacher":"teacher_demand_aligned"}.get(method,"functional_ff_adapted")
        self.base=make_actor(source,E2,self.base_seed,calibration_path=CALIBRATION,adapted_root=E3).actor
        calibration=json.loads(CALIBRATION.read_text(encoding="utf-8"))
        self.tracker=ExcitationMatchedCalibratedTracker(calibration)
        self.weights=None
        if method not in ("ff","pooled","ter","teacher","heuristic"):
            with np.load(Path(model_root)/"models"/self.feature_method/f"{seed}.npz") as z:
                self.weights={k:z[k].copy() for k in z.files}
        self.offsets=coordinated_offsets()

    def reset(self,n=1):
        self.base.reset(n);self.tracker.reset();self.history=[]
        self.previous=np.tile([1.,0.],(4,1));self.correction=np.zeros((4,2));self.step=0
        self.action=0;self.eta=np.ones(8)

    def __call__(self,obs):
        if self.method=="teacher":
            self.base(obs);raw=self.base.activity[0].copy()
        else:raw=self.base(obs).copy()
        es,ep=self.tracker.update_from_obs(obs);self.eta=np.r_[es,ep]
        current=np.r_[obs[0].ravel(),obs[1].ravel()]
        if self.step>=42 and self.method not in ("ff","pooled","ter","teacher"):
            if self.step%5==0:
                features=feature_set(current,self.previous,self.history,self.eta)
                if self.method=="heuristic":
                    unmet=features["routing"][-8:]
                    self.correction=np.einsum("a,aij->ij",unmet,self.offsets[25:])/max(float(unmet.sum()),1.)
                    self.action=int(np.argmax(unmet))+25
                else:
                    w=self.weights;x=(features[self.feature_method]-w["mean"])/w["std"]
                    logits=np.tanh(x@w["w1"].T+w["b1"])@w["w2"].T+w["b2"]
                    if self.method.endswith("_axis"):logits=logits[:17]
                    self.action=int(np.argmax(logits));self.correction=self.offsets[self.action].copy()
            raw=np.clip(raw+self.scale*self.correction,0,1)
        self.tracker.record_command(obs,raw)
        self.history.append(np.r_[current,raw.ravel()]);self.history=self.history[-128:]
        self.previous=raw.copy();self.step+=1
        return raw


def rollout(method,seed,w,hidden,model_root,scale=1.):
    actor=RecruitmentPolicy(method,seed,model_root,scale)
    plant=TransientFaultPlant(scheduled_faults(w,bool(hidden)))
    settle(plant,actor,w["phase0"])
    rows=[];positive_work=0.
    for step in range(320):
        t=step*.02;heading,speed=demand(w,t);obs=plant.observe(heading,speed,t)
        raw=actor(obs);ramp=min(t/.8,1.)
        applied=(1-ramp)*np.tile([1.,0.],(4,1))+ramp*raw
        advance(plant,applied,t)
        body,error,verror,fall=state_record(plant,heading,speed)
        positive_work+=.02*float(np.maximum(plant.torque[plant.act]*plant.data.qvel[plant.vadr],0).sum())
        rows.append(dict(time=t+.02,observation=np.r_[obs[0].ravel(),obs[1].ravel()],body=body,
            error=error,speed_error=verror,raw=raw,eta=actor.eta.copy(),action=actor.action,
            correction=actor.correction.copy(),fall=fall))
        if fall:break
    trace={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    time_axis=np.arange(1,321)*.02
    error=np.full(320,np.pi);ve=np.full(320,.5)
    error[:len(rows)]=np.abs(trace["error"]);ve[:len(rows)]=np.abs(trace["speed_error"])
    metric=dict(method=method,seed=seed,base_id=w["base_id"],hidden=hidden,
        family=w["family"],mode=w["mode"],severity=w["severity"],profile=w["profile"],
        leg=w["leg"],fall=bool(rows[-1]["fall"]),observed_seconds=len(rows)*.02,
        work=positive_work,max_tilt=float(np.abs(trace["body"][:,3:5]).max()))
    windows=dict(pre=(.84,w["onset"]),fault=(w["onset"],w["release"]),
        recovery=(w["release"],6.4),early=(w["onset"],w["onset"]+.5))
    for name,(a,b) in windows.items():
        mask=(time_axis>=a)&(time_axis<b)
        metric[name+"_heading_iae"]=float(.02*error[mask].sum())
        metric[name+"_speed_iae"]=float(.02*ve[mask].sum())
    metric["selection_changes"]=int(np.count_nonzero(np.diff(trace["action"])))
    return metric,trace


def control_worker(task):
    method,seed,w,hidden,model_root,scale,out=task
    start=time.perf_counter();metric,trace=rollout(method,seed,w,hidden,model_root,scale)
    path=Path(out)/"traces"/method/str(seed);path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/f"{w['base_id']:03d}_{hidden}.npz",**trace)
    metric["wall_seconds"]=time.perf_counter()-start
    return metric


def evaluate(out,model_root,seed=1242202,count=16,methods=None,seeds=(3501,3502),scale=1.,workers=8):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    cases=worlds(seed,count)
    methods=list(methods or ["ff","pooled","ter","current","short","long","efficacy","routing","heuristic"])
    protocol=dict(world_seed=seed,count=count,methods=methods,model_seeds=list(seeds),
        model_root=str(model_root),correction_scale=scale,policy_dt=.02,decision_dt=.10,
        horizon=6.4,parameter_selection=False,
        note="Online actors receive observations and own action history only. True schedules are evaluator/environment metadata.")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    (out/"worlds.json").write_text(json.dumps(cases,indent=2),encoding="utf-8")
    tasks=[(m,s,w,h,str(model_root),scale,str(out)) for m in methods for s in seeds for w in cases for h in (0,1)]
    rows=[];started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(control_worker,tasks):
            rows.append(row)
            if len(rows)%32==0:print(f"Continuous {len(rows)}/{len(tasks)} in {time.perf_counter()-started:.1f}s",flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/"episodes.csv",index=False)
    metrics=[c for c in frame if c.endswith("iae")]+["fall","max_tilt","selection_changes"]
    frame.groupby(["method","hidden"])[metrics].mean().to_csv(out/"summary.csv")
    (out/"complete.json").write_text(json.dumps(dict(episodes=len(frame),falls=int(frame.fall.sum()),
        wall_seconds=time.perf_counter()-started),indent=2),encoding="utf-8")
    print(frame[frame.hidden==1].groupby("method")[["fault_heading_iae","recovery_heading_iae","fault_speed_iae","recovery_speed_iae","fall"]].mean().to_string(),flush=True)
