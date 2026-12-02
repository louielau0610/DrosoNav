"""Single-core Pilot24 using the native operation census and compiled MPPI kernels."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from channel_competition import rss_compute_audit as audit
from channel_competition.bio_navigation import DEFAULT_CHECKPOINT
from channel_competition.flynav_core import FlyNavCoreNavigator
from channel_competition.modern_baselines import ModernNavigator
from channel_competition.paper_benchmark import _run_one, benchmark_suite, resolve_controller
from channel_competition.paper_statistics import wilcoxon_pair
from workstation.perfect_common import MODELS, ROOT, SEEDS, read, write

FULL="flynav_core_v2"
ATTN="track_attn_gru_m2"


def metrics(values):
    v=np.asarray(values)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid Pilot24 samples")
    return dict(n=len(v),mean_ms=float(v.mean()),median_ms=float(np.median(v)),
                p95_ms=float(np.percentile(v,95)),p99_ms=float(np.percentile(v,99)),max_ms=float(v.max()))


def capture_windows():
    # A serial MuJoCo replay captures inputs in Phase 3, before the idle gate.
    audit.ROOT=ROOT/"compute_inputs"
    runtime=audit.ROOT/"runtime"
    runtime.mkdir(parents=True,exist_ok=True)
    p=resolve_controller(FULL+"_s101",MODELS,runtime,True,telemetry=False,backend="openvino")
    for c in benchmark_suite():
        windows=audit.shared_windows(c,p)
        if list(map(len,windows))!=[5,5,5]:
            raise ValueError(c["spec"]["name"])


def shared(cases,folder,tuned):
    reference=resolve_controller(FULL+"_s101",MODELS,folder,True,telemetry=False,backend="openvino")
    methods=[FULL,*[f"{engine}_{n}" for engine in ("numpy","openvino","torchscript") for n in (64,384)],*tuned]
    # Compile and warm on dummy inputs outside the timer, including the final K=1 reevaluation.
    course=SimpleNamespace(goal=np.array([4.,0.,0.]),limits=[-2.,8.,-3.,3.])
    nav=audit.ClassicalNavigator(course,"mppi",parameters=audit.PARAMETERS)
    for engine in ("openvino","torchscript"):
        for n in (1,64,384):
            sample=audit.pack(nav,np.zeros((n,nav.p.mppi_horizon_steps,2)),np.zeros(3),np.zeros(2),np.empty((0,8)))
            audit.kernel(engine,n)(sample)
    samples={m:{} for m in methods}
    for i,case in enumerate(cases):
        name=case["spec"]["name"]
        complete=folder/"shared_cases"/f"{name}.json"
        if complete.is_file():
            data=read(complete)
            if set(data)!=set(methods) or any(len(t)!=15 for t in data.values()):
                raise ValueError(complete)
            for m,ticks in data.items():
                samples[m][name]=ticks
            continue
        import pickle
        with (ROOT/"compute_inputs/pilot_inputs"/f"{name}.pkl").open("rb") as f:
            windows=pickle.load(f)
        course=SimpleNamespace(goal=np.array(case["spec"]["goal"]),limits=case["spec"]["limits"])
        for m in methods[i%len(methods):]+methods[:i%len(methods)]:
            ticks=[]
            for window in windows:
                if m==FULL:
                    nav=FlyNavCoreNavigator(course,reference["controller_checkpoint"],case["intent_seed"],
                                            runtime=reference["controller_runtime"],backend="openvino")
                elif m in tuned:
                    nav=ModernNavigator(course,m,tuned[m])
                else:
                    engine,k=m.split("_")
                    options=dict(parameters=audit.PARAMETERS|dict(mppi_samples=int(k)),seed=case["seed"])
                    nav=(audit.ClassicalNavigator(course,"mppi",**options) if engine=="numpy" else
                         audit.CompiledMPPI(course,"mppi",engine=engine,**options))
                nav.trace_activity=()
                for args in window:
                    nav.command(*args)
                    ticks.append(nav.trace[-1]["decision_ms"])
            if len(ticks)!=15:
                raise ValueError(name)
            samples[m][name]=ticks
        write(complete,{m:samples[m][name] for m in methods})
    result={}
    for m,records in samples.items():
        effect={}
        for name,vals in records.items():
            base,side=name.rsplit("_",1)
            effect.setdefault(base,{})[side]=float(np.mean(vals)-np.mean(samples[FULL][name]))
        assert len(effect)==12
        mirror=[(s["L"]+s["R"])/2 for s in effect.values()]
        result[m]=dict(**metrics(np.concatenate(list(records.values()))),by_case_ticks_ms=records,
                       paired_12_mirror_wilcoxon=wilcoxon_pair(mirror,np.zeros(12)))
    return result


def pilot(cases,folder):
    presets={}
    for m in (FULL,ATTN):
        for seed in SEEDS:
            name=f"{m}_s{seed}"
            presets[name]=resolve_controller(name,MODELS if m==FULL else ROOT/"trained_models",
                                             folder,True,telemetry=False,backend="openvino")
    names=list(presets)
    rows={n:[] for n in names}
    for i,case in enumerate(cases):
        for name in names[i%len(names):]+names[:i%len(names)]:
            path=folder/"pilot"/name/case["spec"]["name"]/"paper_episode.json"
            if path.exists():
                row=read(path)
            else:
                row=_run_one((folder/"pilot",case,name,DEFAULT_CHECKPOINT,presets[name]))
            ticks=read(Path(row["neural_trace"]))
            assert len(ticks)==row["decisions"]
            rows[name].extend((r["decision_ms"],r["policy_ms"]) for r in ticks)
    result={}
    for m in (FULL,ATTN):
        sub=[rows[f"{m}_s{s}"] for s in SEEDS]
        v=np.concatenate(sub)
        result[m]=dict(complete_decision=metrics(v[:,0]),policy_only=metrics(v[:,1]),
                       per_seed={s:metrics(np.asarray(x)[:,0]) for s,x in zip(SEEDS,sub)})
    return result


def measure():
    affinity=os.sched_getaffinity(0)
    if len(affinity)!=1 or any(os.getenv(k)!="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")):
        raise RuntimeError("Expected one pinned native thread")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder=Path(os.environ["DROSONAV_TIMING_DIR"]).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    audit.ROOT=folder
    cases=benchmark_suite()
    counts=audit.neural_counts((FULL,),MODELS)[FULL]
    assert counts["parameter_bytes"]==912*4 and counts["state_bytes"]==81*4
    counts["resident_tensor_bytes"]=sum(counts[k] for k in ("parameter_bytes","buffer_bytes","state_bytes"))
    timings=shared(cases,folder,read(ROOT/"planners/locked.json")["selected"])
    write(folder/"measurement.json",dict(workers=1,native_threads=1,logical_cpu=next(iter(affinity)),counts=counts,
          scope="Native scalar convention (matrix MAC=2 FLOPs, named elementwise transcendentals=one operation). Resident actor tensor storage excludes runtime, activation workspace and critic.",
          shared_reference="flynav_core_v2_s101",precision=dict(openvino="FP32",torchscript="FP64",numpy="FP64"),windows_per_case=3,ticks_per_window=5,shared=timings,
          pilot24=pilot(cases,folder)))


if __name__=="__main__":
    import sys
    {"capture":capture_windows,"measure":measure}[sys.argv[1]]()
