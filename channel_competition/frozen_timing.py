"""Single-process CPU timings on identical causal inputs along two frozen v37 paths."""
import os
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from contextlib import ExitStack
from copy import deepcopy
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch
import platform

import numpy as np
import torch

from channel_competition import classical_navigation as classical
from channel_competition.bio_navigation import BioNavigator
from channel_competition.frozen_comparison import ARCHIVE,MODELS,PARAMETERS,ROOT,RUN,bio_simulation,read,save_json


def capture(key,archive):
    case,intent = archive["freeze"]["conditions"][key]
    frames = []
    def probe(pose,twist,variance,tracks,step,elapsed):
        if frames and step-frames[-1][4]<5:
            return
        frames.append((pose.copy(),twist.copy(),variance,deepcopy(tracks),step,elapsed))
    folder = RUN/"timing"/key
    folder.mkdir(parents=True,exist_ok=True)
    plan = bio_simulation.protocol("object_axis")
    plan.update(deadline_s=110.,associate_detections=True,remember_box_axes=True,
                align_start_after_warmup=True,stop_on_contact=True,intent_seed=intent,
                bio_checkpoint=str(MODELS["v37"]),decision_probe=probe)
    row = bio_simulation.navigate((folder,case["spec"],case["seed"],plan,None,False))
    truth = np.array([s["command"] for s in read(row["controller"]["trace"])])
    archived = archive["fresh_episodes"]["v37"][key]
    if (row["safe_completed"],row["elapsed_s"])!=(archived["safe"],archived["time_s"]):
        raise ValueError("Timing path differs from frozen outcome")
    return frames,truth


def quantiles(values):
    return dict(p50_ms=float(np.median(values)),p95_ms=float(np.quantile(values,.95)),
                p99_ms=float(np.quantile(values,.99)),over_100ms_fraction=float(np.mean(values>100.)))


def replay(method,samples,entry,frames,truth):
    case,intent = entry
    spec = case["spec"]
    course = SimpleNamespace(goal=np.array(spec["goal"]),limits=spec["limits"])
    core_ms = []
    def timed(fn):
        def call(*args,**kwargs):
            tick = perf_counter_ns()
            output = fn(*args,**kwargs)
            core_ms.append((perf_counter_ns()-tick)*1e-6)
            return output
        return call
    policy,adapter,chain = [],[],[]
    with ExitStack() as stack:
        if method=="v37":
            nav = BioNavigator(course,MODELS["v37"],sampling_seed=case["seed"],intent_seed=intent)
            stack.enter_context(patch.object(nav.model,"step",timed(nav.model.step)))
        else:
            params = read(PARAMETERS)
            if samples:
                params["mppi_samples"] = samples
            nav = classical.ClassicalNavigator(course,method,case["seed"],params,ROOT/"models/response.json")
            stack.enter_context(patch.object(nav,method,timed(getattr(nav,method))))
            stack.enter_context(patch.object(classical,"observed_route",timed(classical.observed_route)))
        commands = []
        for pose,twist,variance,tracks,step,sensing in frames:
            core_ms.clear()
            tick = perf_counter_ns()
            cmd = nav.command(pose,twist,variance,tracks,step)
            elapsed = (perf_counter_ns()-tick)*1e-6
            commands.append(cmd)
            policy.append(sum(core_ms))
            adapter.append(elapsed)
            chain.append(sensing+elapsed)
    if method=="v37":
        np.testing.assert_array_equal(commands,truth)
    return dict(updates=len(frames),warmup_excluded=10,policy=quantiles(np.array(policy[10:])),
                adapter=quantiles(np.array(adapter[10:])),chain=quantiles(np.array(chain[10:])),
                sensor_frontend=quantiles(np.array([f[-1] for f in frames[10:]])))


def main():
    if (RUN/"timing.json").exists():
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    archive = read(ARCHIVE)
    results = {}
    methods = [("v37",None),("mppi",384),("dwa",None),("mppi",8),("mppi",32),("mppi",96)]
    for i,key in enumerate(("four_a","cross_a")):
        frames,truth = capture(key,archive)
        results[key] = {}
        for method,samples in (methods if i==0 else reversed(methods)):
            label = method if samples in (384,None) else f"mppi_{samples}"
            results[key][label] = replay(method,samples,archive["freeze"]["conditions"][key],frames,truth)
    limit = max(10,5*int(np.ceil(max(r["v37"]["chain"]["p95_ms"] for r in results.values())/5)))
    eligible = [n for n in (8,32,96,384) if all(r["mppi" if n==384 else f"mppi_{n}"]["chain"]["p95_ms"]<=limit for r in results.values())]
    save_json(RUN/"timing.json",dict(results=results,chain_budget_ms=limit,samples=max(eligible) if eligible else 8,
        qualified=bool(eligible),threads=1,processor=platform.processor(),numpy=np.__version__,torch=torch.__version__,
        scope="CPU, sequential methods on identical v37 observations. Core: neural step or A* plus local planner. Chain: shared simulated sensing/localization/association and diagnostic bookkeeping plus controller adapter and trace; excludes physics, gait, capture copying, sensor transport and actuation. First 10 updates excluded; no delay injected.",
        budget_rule="Largest of 8,32,96,384 samples meeting both route p95 chain limits. Limit is the slower v37 p95 rounded up to 5 ms, at least 10 ms; use 8 as unmatched diagnostic if none fit."))


if __name__=="__main__":
    main()

