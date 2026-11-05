"""Finite E7 tail-aware policy improvement with separated physical objectives."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .e4_world import restore, demand, advance, state_record
from .e5_recruitment import worlds
from .e5_decision import fit_decisions
from .e6_control import features
from .e7_control import actor_for, simulate, evaluate

COLUMNS = ["heading","speed","fault_heading","fault_speed","recovery_heading","recovery_speed","fall","seconds"]


def branch_cost(plant, anchor, w, action):
    """One physical tail rollout; the short cost is an exact saved prefix."""
    actor = restore(plant,anchor)
    count = round((6.4-anchor["time"])/.02)
    values = np.zeros((count,6))
    fall = False
    for step in range(count):
        t = anchor["time"]+step*.02
        obs = plant.observe(*demand(w,t),t)
        raw = actor(obs,forced_action=action if step<5 else None)
        advance(plant,raw,t)
        _,error,ve,fall = state_record(plant,*demand(w,t))
        values[step,:2] = .02*np.array([abs(error),abs(ve)])
        end = t+.02
        if w["onset"]<=end<w["release"]:
            values[step,2:4] = values[step,:2]
        if w["release"]<=end<6.4:
            values[step,4:6] = values[step,:2]
        if fall:
            for missing in range(step+1,count):
                end = anchor["time"]+(missing+1)*.02
                values[missing,:2] = .02*np.array([np.pi,.5])
                if w["onset"]<=end<w["release"]:
                    values[missing,2:4] = values[missing,:2]
                if w["release"]<=end<6.4:
                    values[missing,4:6] = values[missing,:2]
            break
    short_count = min(75,count)
    observed = (step+1)*.02
    short = np.r_[values[:short_count].sum(0),float(fall and step<short_count),min(observed,short_count*.02)]
    long = np.r_[values.sum(0),float(fall),observed]
    return short,long


def branch_worker(task):
    w,seed,source,model_root,out,anchor_indices = task
    out = Path(out)
    saved,rows,sources = {},[],[]
    times = [round((w["onset"]+.2)/.1)*.1,round((w["switch"]+.1)/.1)*.1,
             round((w["release"]+.1)/.1)*.1,round((w["release"]+.7)/.1)*.1]
    times = [times[i] for i in anchor_indices]
    for hidden in (0,1):
        metric,trace,plant,anchors = simulate(actor_for(source,seed,model_root),w,hidden,times)
        np.savez_compressed(out/"sources"/f"{w['base_id']:03d}_{hidden}.npz",**trace)
        sources.append(dict(seed=seed,source=source,**metric))
        for anchor in anchors:
            anchor["index"] = anchor_indices[anchor["index"]]
            tag = f"a{anchor['index']}_z{hidden}"
            saved[tag+"_x"] = features(anchor["observation"],anchor["previous"],np.zeros(8),"action")
            results = [branch_cost(plant,anchor,w,a) for a in range(33)]
            saved[tag+"_short"],saved[tag+"_long"] = np.asarray(results).transpose(1,0,2)
            rows.append(dict(base_id=w["base_id"],anchor=anchor["index"],hidden=hidden,seed=seed,
                time=anchor["time"],source=source,mode=w["mode"],family=w["family"],tag=tag))
    np.savez_compressed(out/"branches"/f"{w['base_id']:03d}.npz",**saved)
    return rows,sources


def collect(out,world_seed,count=16,seed=3701,source="closed_action",model_root=None,workers=4,
            anchor_indices=(0,1,2,3)):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"branches").mkdir()
    (out/"sources").mkdir()
    cases = worlds(world_seed,count)
    (out/"worlds.json").write_text(json.dumps(cases,indent=2),encoding="utf-8")
    (out/"protocol.json").write_text(json.dumps(dict(world_seed=world_seed,base_worlds=count,
        seed=seed,source=source,model_root=str(model_root),columns=COLUMNS,candidates=33,
        anchor_indices=list(anchor_indices),
        pulse_seconds=.1,long_horizon="6.4-start",short_horizon="min(1.5,6.4-start), same physical prefix",
        schedule_used_only_for_offline_sampling_and_costs=True),indent=2),encoding="utf-8")
    started = time.perf_counter()
    rows,sources = [],[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch,source_rows in pool.map(branch_worker,[(w,seed,source,str(model_root),str(out),anchor_indices) for w in cases]):
            rows.extend(batch)
            sources.extend(source_rows)
            print(f"E7 branches {len(rows)*33}/{count*2*len(anchor_indices)*33}; {time.perf_counter()-started:.1f}s",flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"anchors.csv",index=False)
    sf = pd.DataFrame(sources)
    sf.to_csv(out/"source_episodes.csv",index=False)
    falls = branches = 0
    simulated = 0.
    for w in cases:
        with np.load(out/"branches"/f"{w['base_id']:03d}.npz") as z:
            for key in z.files:
                if key.endswith("_long"):
                    falls += int(z[key][:,6].sum())
                    branches += len(z[key])
                    simulated += float(z[key][:,7].sum())
    (out/"complete.json").write_text(json.dumps(dict(branches=branches,falls=falls,
        branch_simulated_seconds=simulated,source_runs=len(sf),source_falls=int(sf.fall.sum()),
        source_simulated_seconds=float(sf.observed_seconds.sum()),settle_simulated_seconds=len(sf),
        wall_seconds=time.perf_counter()-started),indent=2),encoding="utf-8")


def dataset(paths,label):
    rows,x,y = [],[],[]
    for directory in map(Path,paths):
        frame = pd.read_csv(directory/"anchors.csv")
        for base,group in frame.groupby("base_id"):
            with np.load(directory/"branches"/f"{base:03d}.npz") as z:
                for r in group.to_dict("records"):
                    rows.append(r)
                    x.append(z[r["tag"]+"_x"])
                    y.append(z[r["tag"]+"_"+label])
    return pd.DataFrame(rows),np.asarray(x),np.asarray(y)


def objective(y,scales,physical_scale):
    """Minimax standardized regret across fault/recovery heading and speed."""
    phase = y[:,:,2:6]
    regret = (phase-phase.min(1,keepdims=True))/scales
    score = regret.max(2)*physical_scale+20*y[:,:,6]
    return np.stack([score,y[:,:,0],y[:,:,1]],axis=-1)


def fit(out,data_paths,seeds=(3701,3702),labels=("long","short"),method_prefix="e7_",updates=600):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    summaries,details,diagnostics = [],[],[]
    for seed in seeds:
        paths = [p.format(seed=seed) for p in data_paths]
        row,x,long = dataset(paths,"long")
        if set(row.seed)!={seed}:
            raise ValueError("Student-induced states must remain within their source seed")
        spans = np.ptp(long[:,:,2:6],axis=1)
        scales = np.array([np.median(c[c>0]) for c in spans.T])
        physical_scale = float(np.median(np.ptp(long[:,:,0]+1.5*long[:,:,1],axis=1)))
        row = row.drop(columns="seed")
        scores = {}
        for label in labels:
            _,_,y = dataset(paths,label)
            costs = objective(y,scales,physical_scale)
            scores[label] = costs[:,:,0]
            method = method_prefix+label
            dest = out/"fits"/str(seed)/label
            fit_decisions(row,{method:x},costs,row,{method:x},costs,dest,seeds=(seed,),updates=updates)
            target = out/"models"/method
            target.mkdir(parents=True,exist_ok=True)
            (target/f"{seed}.npz").write_bytes((dest/"models"/method/f"{seed}.npz").read_bytes())
            summaries.append(pd.read_csv(dest/"training.csv"))
        if "short" in scores and "long" in scores:
            short_best,long_best = scores["short"].argmin(1),scores["long"].argmin(1)
            for i,r in row.iterrows():
                diagnostics.append(dict(seed=seed,**r.to_dict(),different_best=bool(short_best[i]!=long_best[i]),
                    short_best=int(short_best[i]),long_best=int(long_best[i]),
                    long_regret_of_short=float(scores["long"][i,short_best[i]]-scores["long"][i,long_best[i]]),
                    long_heading_difference=float(long[i,short_best[i],0]-long[i,long_best[i],0]),
                    long_speed_difference=float(long[i,short_best[i],1]-long[i,long_best[i],1])))
        details.append(dict(seed=seed,states=len(row),paths=paths,phase_scales=scales.tolist(),physical_scale=physical_scale))
    pd.concat(summaries).to_csv(out/"training.csv",index=False)
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(out/"horizon_diagnostics.csv",index=False)
    (out/"protocol.json").write_text(json.dumps(dict(seeds=list(seeds),labels=list(labels),
        hidden=12,updates=updates,allocated_parameters=957,active_parameters=861,
        details=details,objective="max of standardized four-window candidate regrets; see docs/archive/stages/e7/e7_protocol.md",
        final_checkpoint_only=True,development_used_for_gradient=False),indent=2),encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out",required=True)
    c.add_argument("--world-seed",type=int,required=True)
    c.add_argument("--seed",type=int,required=True)
    c.add_argument("--count",type=int,default=16)
    c.add_argument("--source",default="closed_action")
    c.add_argument("--models")
    c.add_argument("--workers",type=int,default=4)
    c.add_argument("--anchor-indices",nargs="+",type=int,default=[0,1,2,3])
    f = sub.add_parser("fit")
    f.add_argument("--out",required=True)
    f.add_argument("--data",nargs="+",required=True)
    f.add_argument("--seeds",nargs="+",type=int,default=[3701,3702])
    f.add_argument("--labels",nargs="+",default=["long","short"])
    f.add_argument("--method-prefix",default="e7_")
    e = sub.add_parser("evaluate")
    e.add_argument("--out",required=True)
    e.add_argument("--models",required=True)
    e.add_argument("--world-seed",type=int,default=1442201)
    e.add_argument("--count",type=int,default=16)
    e.add_argument("--seeds",nargs="+",type=int,default=[3701,3702])
    e.add_argument("--methods",nargs="+",default=["e7_long","e7_short","closed_action","e5_current","heuristic"])
    e.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    if a.command=="collect":
        collect(a.out,a.world_seed,a.count,a.seed,a.source,a.models,a.workers,tuple(a.anchor_indices))
    elif a.command=="fit":
        fit(a.out,a.data,tuple(a.seeds),tuple(a.labels),a.method_prefix)
    else:
        evaluate(a.out,a.models,a.world_seed,a.count,tuple(a.seeds),tuple(a.methods),a.workers)


if __name__=="__main__":
    main()
