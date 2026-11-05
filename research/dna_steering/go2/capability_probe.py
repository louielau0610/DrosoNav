"""Bounded response measurements of frozen controllers; no navigation or fitting."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .e6_control import actor_for, ROOT
from .e4_world import TransientFaultPlant, settle, advance, capture, restore, state_record


def body(plant):
    return state_record(plant, 0., 0.)[0]


def first_run(mask, count):
    hits = np.convolve(mask.astype(int), np.ones(count, int), mode="valid")
    indices = np.flatnonzero(hits == count)
    return int(indices[0]) if len(indices) else None


def sample(plant, actor, heading, speed, t, ramp=False):
    before = body(plant)
    obs = plant.observe(heading, speed, t)
    raw = actor(obs)
    applied = raw
    if ramp:
        weight = min(t/.8, 1.)
        applied = (1-weight)*np.tile([1., 0.], (4, 1))+weight*raw
    advance(plant, applied, t)
    after = body(plant)
    return dict(time=t+.02, before=before, after=after, raw=raw.copy(),
                filtered=plant.filtered_activity.copy(), target=np.array([heading, speed]),
                observation=np.r_[obs[0].ravel(), obs[1].ravel()],
                fall=bool(after[2]<.17 or np.abs(after[3:5]).max()>.9))


def arrays(rows):
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}


def worker(task):
    method, seed, speed, phase, out = task
    name = f"{method}_{seed}_v{speed:.2f}_p{phase:.1f}"
    dest = Path(out)/"raw"/name
    dest.mkdir(parents=True)
    actor = actor_for(method, seed, ROOT/"go2_e6_frozen_study_20261104_01")
    plant = TransientFaultPlant([])
    settle(plant, actor, phase)
    source = [sample(plant, actor, 0., speed, step*.02, True) for step in range(150)]
    np.savez_compressed(dest/"source.npz", **arrays(source))
    anchor = capture(plant, actor)
    initial = body(plant)
    np.savez_compressed(dest/"initial.npz", body=initial, qpos=plant.data.qpos,
                        qvel=plant.data.qvel, filtered=plant.filtered_activity, torque=plant.torque)
    modes = [("healthy", None, None)]+[(f"{mode}_{leg}", mode, leg)
              for mode in ("prop_loss", "brake_loss") for leg in (0, 2)]
    commands = dict(continue_forward=(0., speed), left=(.5, speed), right=(-.5, speed), stop=(0., 0.))
    metrics = []
    for condition, mode, leg in modes:
        traces = {}
        for command, (angle, target_speed) in commands.items():
            clone = TransientFaultPlant([])
            copied_actor = restore(clone, anchor)
            assert np.array_equal(clone.data.qpos, anchor["data"].qpos)
            assert np.array_equal(clone.data.qvel, anchor["data"].qvel)
            if mode:
                clone.faults = [dict(mode=mode, leg=leg, severity=.40, onset=3., end=5., ramp_seconds=0.)]
            rows = []
            for step in range(200):
                row = sample(clone, copied_actor, initial[5]+angle, target_speed, 3.+step*.02)
                rows.append(row)
                if row["fall"]:
                    break
            trace = arrays(rows)
            np.savez_compressed(dest/f"{condition}_{command}.npz", **trace)
            traces[command] = trace
        reference = traces["continue_forward"]["after"]
        for command, trace in traces.items():
            states = trace["after"]
            t = trace["time"]-3.
            xy_speed = np.linalg.norm(states[:, 6:8], axis=1)
            delta = states[:, :2]-initial[:2]
            forward = delta@np.array([np.cos(initial[5]), np.sin(initial[5])])
            yaw = np.unwrap(np.r_[initial[5], states[:, 5]])[1:]-initial[5]
            metric = dict(source=name, method=method, seed=seed, speed_target=speed,
                          phase=phase, condition=condition, command=command,
                          initial_speed=float(np.linalg.norm(initial[6:8])),
                          fall=bool(trace["fall"].any()), observed_seconds=float(t[-1]),
                          final_speed=float(xy_speed[-1]), final_yaw=float(yaw[-1]),
                          max_forward_4s=float(forward.max()), near_rest_time=None,
                          near_rest_distance=None, response_onset=None, arc_radius_fault=None)
            for label, a, b in (("fault_end", 1.6, 2.), ("released_end", 3.6, 4.)):
                mask = (t>a-1e-8)&(t<=b+1e-8)
                metric[label+"_speed"] = float(xy_speed[mask].mean()) if mask.any() else None
                metric[label+"_yaw_rate"] = float(states[mask, 11].mean()) if mask.any() else None
            for stamp in (.1, .5, 1., 2., 4.):
                k = round(stamp/.02)-1
                metric[f"speed_{stamp:g}s"] = float(xy_speed[k]) if k<len(t) else None
                metric[f"forward_{stamp:g}s"] = float(forward[k]) if k<len(t) else None
                metric[f"yaw_{stamp:g}s"] = float(yaw[k]) if k<len(t) else None
            if command == "stop":
                k = first_run(xy_speed<=.03, 10)
                if k is not None:
                    metric["near_rest_time"] = float(t[k])
                    metric["near_rest_distance"] = float(max(0., forward[:k+1].max()))
            if command in ("left", "right") and len(t)>=100:
                length = np.linalg.norm(np.diff(states[49:100,:2], axis=0), axis=1).sum()
                angle = abs(yaw[99]-yaw[49])
                if angle>.05:
                    metric["arc_radius_fault"] = float(length/angle)
            if command != "continue_forward":
                n = min(len(reference), len(states))
                difference = (xy_speed[:n]-np.linalg.norm(reference[:n,6:8],axis=1)
                              if command=="stop" else states[:n,11]-reference[:n,11])
                k = first_run(np.abs(difference)>(.02 if command=="stop" else .05), 5)
                if k is not None:
                    metric["response_onset"] = float(t[k])
            metrics.append(metric)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    tasks = [(m,s,v,p,str(out)) for m in ("closed_action", "e5_current", "heuristic")
             for s in (3601,3602) for v in (.14,.20) for p in (0.,.5)]
    (out/"protocol.json").write_text(json.dumps(dict(source_tasks=tasks, branch_seconds=4.,
        fault_seconds=2., remaining_function=.40, physics_dt=.002, raw_dt=.02,
        planned_branches=480, new_training=False, obstacles=False,
        note="Cloned counterfactual capability response only; no H1/H2/H3 avoidance test."),indent=2),encoding="utf-8")
    started = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(worker, tasks)):
            rows.extend(result)
            print(f"source {index+1}/24; branches {len(rows)}/480; {time.perf_counter()-started:.1f}s",flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"measurements.csv", index=False)
    (out/"complete.json").write_text(json.dumps(dict(sources=len(tasks), branches=len(rows),
        falls=int(frame.fall.sum()), simulated_seconds=float(frame.observed_seconds.sum()+len(tasks)*4),
        wall_seconds=time.perf_counter()-started),indent=2),encoding="utf-8")
    print(frame.groupby(["method","command"])[["final_speed","near_rest_time","response_onset"]].mean().to_string())


if __name__ == "__main__":
    main()
