"""E7 causal action-only heads and paired full-episode evaluation."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .e6_control import E6Policy, ROOT, actor_for as old_actor
from .e4_world import (TransientFaultPlant, demand, scheduled_faults, settle,
                       advance, state_record, capture)
from .e5_recruitment import worlds

E6 = ROOT/"go2_e6_frozen_study_20261104_01"


def actor_for(method, seed, model_root=None):
    """New head seeds map by position to existing E6/E5/trunk model filenames."""
    old_seed = 3601+(seed-3701)%5
    if method.startswith("e7_"):
        actor = E6Policy("closed_action", old_seed, E6)
        with np.load(Path(model_root)/"models"/method/f"{seed}.npz") as z:
            actor.weights = {k:z[k].copy() for k in z.files}
        return actor
    return old_actor(method, old_seed, E6)


def simulate(actor, w, hidden, query_times=()):
    """Environment labels remain evaluator metadata; actor receives observations only."""
    plant = TransientFaultPlant(scheduled_faults(w, bool(hidden)))
    settle(plant, actor, w["phase0"])
    rows, anchors = [], []
    indices = {round(t/.02):i for i,t in enumerate(query_times)}
    work = policy_seconds = 0.
    started = time.perf_counter()
    for step in range(320):
        t = step*.02
        heading, speed = demand(w, t)
        obs = plant.observe(heading, speed, t)
        previous = actor.previous.copy()
        if step in indices:
            anchor = capture(plant, actor)
            anchor.update(time=t, index=indices[step],
                observation=np.r_[obs[0].ravel(), obs[1].ravel()], previous=previous)
            anchors.append(anchor)
        tick = time.perf_counter()
        raw = actor(obs)
        policy_seconds += time.perf_counter()-tick
        ramp = min(t/.8, 1.)
        advance(plant, (1-ramp)*np.tile([1.,0.], (4,1))+ramp*raw, t)
        body, error, ve, fall = state_record(plant, heading, speed)
        work += .02*float(np.maximum(plant.torque[plant.act]*plant.data.qvel[plant.vadr],0).sum())
        rows.append(dict(time=t+.02, observation=np.r_[obs[0].ravel(),obs[1].ravel()],
            previous=previous, target=np.array([heading,speed]), body=body, error=error,
            speed_error=ve, raw=raw.copy(), eta=actor.eta.copy(),
            filtered=plant.filtered_activity.copy(), excitation=actor.tracker.excitation.copy(),
            action=actor.action, correction=actor.correction.copy(), fall=fall))
        if fall:
            break
    trace = {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    errors, speeds = np.full(320,np.pi), np.full(320,.5)
    errors[:len(rows)], speeds[:len(rows)] = np.abs(trace["error"]), np.abs(trace["speed_error"])
    times = (np.arange(320)+1)*.02
    metric = dict(base_id=w["base_id"], hidden=hidden, family=w["family"], mode=w["mode"],
        severity=w["severity"], profile=w["profile"], leg=w["leg"], fall=bool(fall),
        observed_seconds=len(rows)*.02, work=work, max_tilt=float(np.abs(trace["body"][:,3:5]).max()),
        policy_us=1e6*policy_seconds/len(rows),
        tracker_us=1e6*getattr(actor,"tracker_seconds",np.nan)/len(rows),
        rollout_wall_seconds=time.perf_counter()-started)
    for name,(a,b) in dict(pre=(.84,w["onset"]),fault=(w["onset"],w["release"]),
        recovery=(w["release"],6.4),early=(w["onset"],w["onset"]+.5)).items():
        mask = (times>=a)&(times<b)
        metric[name+"_heading_iae"] = float(.02*errors[mask].sum())
        metric[name+"_speed_iae"] = float(.02*speeds[mask].sum())
    metric["selection_changes"] = int(np.count_nonzero(np.diff(trace["action"])))
    metric["saturation_fraction"] = float(((trace["raw"]<=1e-6)|(trace["raw"]>=1-1e-6)).mean())
    return metric, trace, plant, anchors


def evaluation_worker(task):
    method,seed,w,hidden,model_root,out = task
    metric,trace,_,_ = simulate(actor_for(method,seed,model_root),w,hidden)
    dest = Path(out)/"traces"/method/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/f"{w['base_id']:03d}_{hidden}.npz",**trace)
    return dict(method=method,seed=seed,**metric)


def evaluate(out, model_root, world_seed=1442201, count=16, seeds=(3701,3702),
             methods=("e7_long","e7_short","closed_action","e5_current","heuristic"),workers=4):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    cases = worlds(world_seed,count)
    protocol = dict(world_seed=world_seed,base_worlds=count,model_seeds=list(seeds),
        methods=list(methods),model_root=str(model_root),policy_dt=.02,decision_dt=.1,horizon=6.4,
        privileged_policy_inputs=False,seed_mapping="3701+i -> E6 3601+i -> E5 3501+i -> trunk 3301+i",
        timing_note="Observed concurrent CPU call cost, includes inherited trackers; not a hard real-time guarantee.")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    (out/"worlds.json").write_text(json.dumps(cases,indent=2),encoding="utf-8")
    tasks = [(m,s,w,h,str(model_root),str(out)) for m in methods for s in seeds for w in cases for h in (0,1)]
    started = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(evaluation_worker,tasks):
            rows.append(row)
            if len(rows)%32==0:
                print(f"E7 episodes {len(rows)}/{len(tasks)}; {time.perf_counter()-started:.1f}s",flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"episodes.csv",index=False)
    (out/"complete.json").write_text(json.dumps(dict(episodes=len(frame),falls=int(frame.fall.sum()),
        episode_simulated_seconds=float(frame.observed_seconds.sum()),settle_simulated_seconds=len(frame),
        wall_seconds=time.perf_counter()-started),indent=2),encoding="utf-8")
    print(frame[frame.hidden==1].groupby("method")[["fault_heading_iae","recovery_heading_iae",
        "fault_speed_iae","recovery_speed_iae"]].mean().to_string(),flush=True)
