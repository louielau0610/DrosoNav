"""Bounded coordinated S/P decisions, branch data and causal observation features."""
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .e4_world import (TransientFaultPlant,e4_worlds,demand,scheduled_faults,
                       capture,settle,advance)
from .e4_probe import baseline,branch,action_offsets

SIDE=np.array([1.,1.,-1.,-1.])
PARTNER=np.array([1,0,3,2])
METHODS=("current","short","long","efficacy","routing")


def coordinated_offsets():
    """Every candidate assumes a hypothetical leg/channel; no true fault enters this library."""
    patterns=[]
    for leg in range(4):
        partner=PARTNER[leg];contra=np.flatnonzero(SIDE!=SIDE[leg])
        p=np.zeros((4,2));p[partner]=[-.25,.25];p[leg]=[.10,-.10]
        p[contra,0]=.05
        s=np.zeros((4,2));s[partner]=[.25,-.15];s[leg,0]=-.10
        s[contra]=[-.10,.20]
        patterns.extend([p,s])
    full=np.asarray(patterns)
    matched=full*(.25/np.linalg.norm(full.reshape(8,-1),axis=1))[:,None,None]
    return np.concatenate([action_offsets(.25),matched,full])


def worlds(seed,count):
    result=e4_worlds(seed,count)
    rng=np.random.default_rng(seed+97)
    for w in result:
        w["id"]=w["id"].replace("e4_","e5_")
        # Independent severity/profile draws remove E4's fixed severity/profile coupling.
        w["severity"]=float(rng.choice([.10,.40]))
        w["profile"]=str(rng.choice(["ramp","repeat"]))
        w["release"]=float(rng.uniform(4.35,4.65))
    return result


def feature_set(obs,previous,history,eta):
    """Only deployment observations and own past commands; histories exclude current action."""
    g=obs[:7]
    past=np.asarray(history)
    if len(past)<128:
        neutral=np.r_[obs,np.tile([1.,0.],4)]
        past=np.concatenate([np.repeat(neutral[None],128-len(past),axis=0),past],axis=0)
    short=past[-8:].reshape(2,4,35).mean(1).ravel()
    long=past[-128:].reshape(8,16,35).mean(1).ravel()
    common=np.r_[obs,np.asarray(previous).ravel()]
    es,ep=np.asarray(eta).reshape(2,4)
    ds=np.clip((.82-es)/.72,0,1);dp=np.clip((.82-ep)/.72,0,1)
    yaw=np.clip(3.6*g[0]-.35*g[4],-2.2,2.2)
    outer=np.clip((-SIDE*yaw-.05)/.65,0,1.2)
    inner=np.clip((SIDE*yaw-.05)/.65,0,1.2)
    unmet=np.stack([dp*outer,ds*inner],-1).ravel()
    return dict(current=np.asarray(obs),short=np.r_[common,short],long=np.r_[common,long],
        efficacy=np.r_[common,eta],routing=np.r_[common,ds,dp,unmet])


def collect_anchors(plant,actor,w,hidden):
    settle(plant,actor,w["phase0"])
    plant.faults=scheduled_faults(w,bool(hidden))
    history=[];previous=np.tile([1.,0.],(4,1));anchors=[]
    indices={round(t/.02) for t in w["anchor_times"]}
    for step in range(max(indices)+1):
        t=step*.02;obs=plant.observe(*demand(w,t),t)
        if step in indices:
            a=capture(plant,actor)
            current=copy.deepcopy(actor);current(obs)
            a.update(time=t,observation=np.r_[obs[0].ravel(),obs[1].ravel()],
                previous=previous.copy(),history=np.asarray(history[-128:]),
                eta=np.r_[current.tracker.eta_s,current.tracker.eta_p])
            anchors.append(a)
        raw=actor(obs).copy();ramp=min(t/.8,1.)
        advance(plant,(1-ramp)*np.tile([1.,0.],(4,1))+ramp*raw,t)
        history.append(np.r_[obs[0].ravel(),obs[1].ravel(),raw.ravel()]);previous=raw
    return anchors


def branch_worker(task):
    w,out_string,pulses,cloned=task
    out=Path(out_string);plant=TransientFaultPlant([]);actor=baseline()
    offsets=coordinated_offsets();rows=[];saved={}
    for source in (0,) if cloned else (0,1):
        anchors=collect_anchors(plant,actor,w,source)
        for index,anchor in enumerate(anchors):
            for hidden in (0,1) if cloned else (source,):
                plant.faults=scheduled_faults(w,bool(hidden),static=cloned)
                key=f"a{index}_z{hidden}"
                saved.update({key+"_observation":anchor["observation"],key+"_previous":anchor["previous"],
                    key+"_history":anchor["history"],key+"_eta":anchor["eta"]})
                for pulse in pulses:
                    costs=[];traces=[]
                    for action,offset in enumerate(offsets):
                        r,trace,_=branch(plant,anchor,w,anchor["time"],offset,pulse)
                        rows.append(dict(base_id=w["base_id"],anchor=index,hidden=hidden,
                            family=w["family"],mode=w["mode"],leg=w["leg"],profile=w["profile"],
                            severity=w["severity"],pulse=pulse,action=action,
                            library="axis" if action<17 else "norm_matched" if action<25 else "coordinated",
                            **r))
                        costs.append([r[k] for k in ("loss","heading_iae","speed_iae")])
                        padded=np.full((75,23),np.nan);padded[:len(trace)]=trace;traces.append(padded)
                    tag=key+f"_p{round(pulse*100):03d}"
                    saved[tag+"_costs"]=np.asarray(costs)
                    saved[tag+"_traces"]=np.asarray(traces)
    np.savez_compressed(out/"branches"/f"world_{w['base_id']:03d}.npz",**saved)
    return rows


def collect_branches(out,seed,count=16,pulses=(1.2,),cloned=False,workers=8,broad=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/"branches").mkdir()
    cases=worlds(seed,count)
    if broad:
        for w in cases:w["anchor_times"]=[1.60,2.40,3.50,4.90]
    (out/"worlds.json").write_text(json.dumps(cases,indent=2),encoding="utf-8")
    protocol=dict(seed=seed,base_worlds=count,pulses=pulses,cloned=cloned,candidates=33,
        libraries="0:17 axes; 17:25 coordinated L2=.25; 25:33 full coordinated Linf<=.25",
        objective="heading IAE + 1.5 speed IAE + 20 fall",horizon=1.5,
        no_privileged_policy_inputs=True,base_policy="frozen E3 FF3301")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    started=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(branch_worker,[(w,str(out),pulses,cloned) for w in cases]):
            rows.extend(batch);print(f"Coordinated branches {len(rows)} in {time.perf_counter()-started:.1f}s",flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/"branches.csv",index=False)
    # Candidate-library effects at each identical physical anchor, including fault-free controls.
    summaries=[]
    for keys,g in frame.groupby(["base_id","anchor","hidden","pulse"]):
        for name,ids in (("axis",range(17)),("matched_union",range(25)),("full_union",range(33))):
            group=g[g.action.isin(ids)];best=group.loc[group.loss.idxmin()];nom=g[g.action==0].iloc[0]
            summaries.append(dict(zip(["base_id","anchor","hidden","pulse"],keys),
                library=name,family=best.family,mode=best["mode"],action=int(best.action),
                loss=best.loss,heading_iae=best.heading_iae,speed_iae=best.speed_iae,
                benefit=nom.loss-best.loss,heading_benefit=nom.heading_iae-best.heading_iae))
    pd.DataFrame(summaries).to_csv(out/"library_oracles.csv",index=False)
    (out/"complete.json").write_text(json.dumps(dict(branches=len(frame),falls=int(frame.fall.sum()),
        source_runs=count*(1 if cloned else 2),wall_seconds=time.perf_counter()-started),indent=2),encoding="utf-8")
    print(pd.DataFrame(summaries).groupby(["pulse","hidden","library"])[["loss","benefit","heading_benefit"]].mean().to_string(),flush=True)


def load_branches(path,pulse=1.2):
    path=Path(path);cases=json.loads((path/"worlds.json").read_text(encoding="utf-8"))
    rows=[];x={m:[] for m in METHODS};y=[]
    for w in cases:
        with np.load(path/"branches"/f"world_{w['base_id']:03d}.npz") as z:
            for anchor in range(len(w["anchor_times"])):
                for hidden in range(2):
                    key=f"a{anchor}_z{hidden}"
                    features=feature_set(z[key+"_observation"],z[key+"_previous"],z[key+"_history"],z[key+"_eta"])
                    for m in METHODS:x[m].append(features[m])
                    y.append(z[key+f"_p{round(pulse*100):03d}_costs"])
                    rows.append(dict(base_id=w["base_id"],anchor=anchor,hidden=hidden,
                        family=w["family"],mode=w["mode"],leg=w["leg"],profile=w["profile"]))
    return pd.DataFrame(rows),{m:np.asarray(v,dtype=np.float32) for m,v in x.items()},np.asarray(y)
