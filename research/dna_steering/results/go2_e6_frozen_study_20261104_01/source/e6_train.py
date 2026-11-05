"""Paired held-action / replanning cost labels at identical policy-induced states."""
import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .e4_world import (TransientFaultPlant, demand, scheduled_faults, settle, advance,
                       state_record, capture, restore)
from .e5_recruitment import worlds
from .e5_decision import fit_decisions
from .e6_control import ROOT, METHODS, actor_for, features, evaluate


def collect_anchors(plant, actor, w, hidden):
    settle(plant, actor, w["phase0"])
    plant.faults = scheduled_faults(w, bool(hidden))
    # Schedules select offline training queries only; they are never actor inputs.
    times = [round((w["onset"]+.2)/.1)*.1, round((w["switch"]+.1)/.1)*.1,
             round((w["release"]+.1)/.1)*.1, round((w["release"]+.7)/.1)*.1]
    indices = {round(t/.02):i for i,t in enumerate(times)}
    anchors = []
    for step in range(max(indices)+1):
        t = step*.02
        obs = plant.observe(*demand(w,t), t)
        if step in indices:
            a = capture(plant, actor)
            preview = copy.deepcopy(actor)
            preview(obs)
            a.update(time=t, index=indices[step], observation=np.r_[obs[0].ravel(),obs[1].ravel()],
                     previous=actor.previous.copy(), eta=preview.eta.copy())
            anchors.append(a)
        raw = actor(obs)
        ramp = min(t/.8,1.)
        advance(plant, (1-ramp)*np.tile([1.,0.],(4,1))+ramp*raw,t)
    return anchors


def branch_cost(plant, anchor, w, action, held_seconds):
    actor = restore(plant, anchor)
    heading_iae = speed_iae = 0.
    horizon = min(1.5, 6.4-anchor["time"])
    fall = False
    for step in range(round(horizon/.02)):
        t = anchor["time"]+step*.02
        obs = plant.observe(*demand(w,t),t)
        forced = action if step*.02 < held_seconds-1e-9 else None
        raw = actor(obs, forced_action=forced)
        advance(plant,raw,t)
        _, error, ve, fall = state_record(plant,*demand(w,t))
        heading_iae += .02*abs(error)
        speed_iae += .02*abs(ve)
        if fall:
            missing = horizon-(step+1)*.02
            heading_iae += missing*np.pi
            speed_iae += missing*.5
            break
    return [heading_iae+1.5*speed_iae+20*fall, heading_iae, speed_iae, float(fall), (step+1)*.02]


def branch_worker(task):
    w, seed, model_root, source, out = task
    plant = TransientFaultPlant([])
    actor = actor_for(source,seed,model_root)
    saved = {}
    rows = []
    for hidden in (0,1):
        for anchor in collect_anchors(plant,actor,w,hidden):
            tag = f"a{anchor['index']}_z{hidden}"
            saved[tag+"_x"] = features(anchor["observation"],anchor["previous"],anchor["eta"],"eta")
            for label, pulse in (("hold",1.2),("closed",.1)):
                values = np.asarray([branch_cost(plant,anchor,w,a,pulse) for a in range(33)])
                saved[tag+"_"+label] = values
            rows.append(dict(base_id=w["base_id"],anchor=anchor["index"],hidden=hidden,
                seed=seed,time=anchor["time"],source=source,mode=w["mode"],family=w["family"],tag=tag))
    np.savez_compressed(Path(out)/"branches"/f"{w['base_id']:03d}.npz",**saved)
    return rows


def collect(out, world_seed, count=16, seed=3601, model_root=None, on_policy=False, workers=8):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"branches").mkdir()
    cases = worlds(world_seed,count)
    protocol = dict(world_seed=world_seed,base_worlds=count,model_seed=seed,
        on_policy=on_policy,model_root=str(model_root),labels=["hold_1.20s","first_0.10s_then_replan"],
        horizon="min(1.5, 6.4-start)",candidates=33,anchors_per_episode=4,
        same_start_same_continuation=True,loss="heading IAE + 1.5 speed IAE + 20 fall",
        schedule_used_only_for_offline_anchor_sampling=True,
        continuation="frozen E5 current" if not on_policy else "frozen previous-round E6 closed policy; alternating information conditions across worlds",
        shared_student_data="within this model seed only")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    (out/"worlds.json").write_text(json.dumps(cases,indent=2),encoding="utf-8")
    tasks = [(w,seed,str(model_root),
              ("closed_action" if w["base_id"]%2==0 else "closed_eta") if on_policy else "e5_current",
              str(out)) for w in cases]
    rows = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(branch_worker,tasks):
            rows.extend(batch)
            print(f"E6 paired labels {len(rows)*66}/{count*8*66}; {time.perf_counter()-started:.1f}s",flush=True)
    pd.DataFrame(rows).to_csv(out/"anchors.csv",index=False)
    falls = branches = 0
    simulated = 0.
    for w in cases:
        with np.load(out/"branches"/f"{w['base_id']:03d}.npz") as z:
            for key in z.files:
                if key.endswith("_hold") or key.endswith("_closed"):
                    falls += int(z[key][:,3].sum())
                    branches += len(z[key])
                    simulated += float(z[key][:,4].sum())
    (out/"complete.json").write_text(json.dumps(dict(branches=branches,falls=falls,
        branch_simulated_seconds=simulated,source_runs=count*2,
        wall_seconds=time.perf_counter()-started),indent=2),encoding="utf-8")


def dataset(paths, label, information):
    rows, x, y = [], [], []
    for directory in paths:
        directory = Path(directory)
        frame = pd.read_csv(directory/"anchors.csv")
        for base, group in frame.groupby("base_id"):
            with np.load(directory/"branches"/f"{base:03d}.npz") as z:
                for r in group.to_dict("records"):
                    value = z[r["tag"]+"_x"].copy()
                    if information == "action": value[-8:] = 0.
                    x.append(value)
                    y.append(z[r["tag"]+"_"+label][:,:3])
                    rows.append(r)
    return pd.DataFrame(rows),np.asarray(x),np.asarray(y)


def fit(out, data_paths, seeds=(3601,3602), updates=600, speed_guard=False):
    # Each fit_decisions invocation is identical apart from paired cost labels / masked efficacy.
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    summaries = []
    for seed in seeds:
        paths = [p.format(seed=seed) for p in data_paths]
        for label in ("hold","closed"):
            row,x,y = dataset(paths,label,"eta")
            row = row.drop(columns=["seed"])
            prefix = "guard_" if speed_guard else ""
            xs = {prefix+label+"_eta":x.copy(),prefix+label+"_action":x.copy()}
            xs[prefix+label+"_action"][:,-8:] = 0.
            training_costs = y.copy()
            if speed_guard:
                # Offline teacher constraint relative to zero correction, not a deployment guarantee.
                feasible = y[:,:,2] <= y[:,0:1,2]
                margin = np.maximum(np.ptp(y[:,:,0],axis=1),.005)
                infeasible_cost = y[:,:,0].max(1)+margin
                training_costs[:,:,0] = np.where(feasible,y[:,:,0],infeasible_cost[:,None])
            dest = out/"fits"/str(seed)/label
            # Fixed final checkpoint; reuse training rows solely to log fit, no development selection.
            fit_decisions(row,xs,training_costs,row,xs,y,dest,seeds=(seed,),updates=updates)
            for method in xs:
                target = out/"models"/method
                target.mkdir(parents=True,exist_ok=True)
                (target/f"{seed}.npz").write_bytes((dest/"models"/method/f"{seed}.npz").read_bytes())
            summaries.append(pd.read_csv(dest/"training.csv"))
    pd.concat(summaries).to_csv(out/"training.csv",index=False)
    (out/"protocol.json").write_text(json.dumps(dict(seeds=list(seeds),data_paths=data_paths,
        updates=updates,hidden=12,allocated_inputs=43,allocated_parameters=957,
        active_action_parameters=861,active_eta_parameters=957,
        final_checkpoint_only=True,development_used_for_gradient=False,speed_guard=speed_guard,
        speed_guard_definition="Teacher candidate speed IAE <= same-state zero-correction branch; infeasible score above all observed J by max(J range, existing 0.005 label temperature). Learned actor has no oracle feasibility filter."),indent=2),encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out",required=True);c.add_argument("--world-seed",type=int,required=True)
    c.add_argument("--count",type=int,default=16);c.add_argument("--seed",type=int,default=3601)
    c.add_argument("--models");c.add_argument("--on-policy",action="store_true")
    c.add_argument("--workers",type=int,default=8)
    f = sub.add_parser("fit")
    f.add_argument("--out",required=True);f.add_argument("--data",nargs="+",required=True)
    f.add_argument("--seeds",nargs="+",type=int,default=[3601,3602]);f.add_argument("--updates",type=int,default=600)
    f.add_argument("--speed-guard",action="store_true")
    e = sub.add_parser("evaluate")
    e.add_argument("--out",required=True);e.add_argument("--models",required=True)
    e.add_argument("--world-seed",type=int,required=True);e.add_argument("--count",type=int,default=16)
    e.add_argument("--seeds",type=int,nargs="+",default=[3601,3602]);e.add_argument("--methods",nargs="+",default=list(METHODS)+["e5_current","heuristic"])
    e.add_argument("--workers",type=int,default=8)
    a = p.parse_args()
    if a.command == "collect": collect(a.out,a.world_seed,a.count,a.seed,a.models,a.on_policy,a.workers)
    elif a.command == "fit": fit(a.out,a.data,tuple(a.seeds),a.updates,a.speed_guard)
    else: evaluate(a.out,a.models,a.world_seed,a.count,tuple(a.seeds),tuple(a.methods),a.workers)


if __name__ == "__main__": main()
