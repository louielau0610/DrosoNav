"""Post-development causal withdrawal diagnostic; true release is evaluator-only."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .e6_control import rollout
from .e6_analysis import trajectory_diagnostics


def worker(task):
    method,seed,w,model_root,reference,out=task
    metric,trace=rollout(method,seed,w,1,model_root,zero_after_release=True)
    folder=Path(reference)/"traces"/method/str(seed)
    with np.load(folder/f"{w['base_id']:03d}_1.npz") as original,np.load(folder/f"{w['base_id']:03d}_0.npz") as nominal:
        before=trace["time"]<=w["release"]
        prefix_difference=float(np.max(np.abs(trace["body"][before]-original["body"][before])))
        assert prefix_difference==0.,prefix_difference
        diagnostic=trajectory_diagnostics(trace,nominal,w)
        baseline=trajectory_diagnostics(original,nominal,w)
    target=Path(out)/"traces"/method/str(seed)
    target.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target/f"{w['base_id']:03d}_1.npz",**trace)
    return dict(**metric,**diagnostic,original_recovery_delay=baseline["paired_recovery_delay"],
        original_recovery_censored=baseline["paired_recovery_censored"],prefix_difference=prefix_difference)


def run(out,model_root,reference,seed=3601,workers=2):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    reference=Path(reference)
    cases=json.loads((reference/"worlds.json").read_text())
    tasks=[(m,seed,w,str(model_root),str(reference),str(out)) for m in ("closed_action","closed_eta") for w in cases]
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool: rows=list(pool.map(worker,tasks))
    frame=pd.DataFrame(rows)
    original=pd.read_csv(reference/"episodes.csv")
    original=original[(original.seed==seed)&(original.hidden==1)].set_index(["method","base_id"])
    for metric in ("recovery_heading_iae","recovery_speed_iae"):
        old=original[metric].reindex(pd.MultiIndex.from_frame(frame[["method","base_id"]])).to_numpy()
        frame["original_"+metric]=old
        frame["benefit_"+metric]=old-frame[metric]
    frame.to_csv(out/"episodes.csv",index=False)
    frame.groupby("method").mean(numeric_only=True).to_csv(out/"summary.csv")
    (out/"protocol.json").write_text(json.dumps(dict(reference=str(reference),model_root=str(model_root),
        seed=seed,intervention="Force existing zero-offset candidate at every decision after true release",
        privileged_release_for_diagnosis_only=True,deployable_method=False,
        healthy_reference_reused=True,pre_release_prefix_identical=True),indent=2),encoding="utf-8")
    (out/"complete.json").write_text(json.dumps(dict(episodes=len(frame),falls=int(frame.fall.sum()),
        simulated_seconds=float(frame.observed_seconds.sum()+len(frame)),
        wall_seconds=time.perf_counter()-started),indent=2),encoding="utf-8")
    print(frame.groupby("method")[["benefit_recovery_heading_iae","benefit_recovery_speed_iae","original_recovery_censored","paired_recovery_censored"]].mean().to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True);p.add_argument("--models",required=True)
    p.add_argument("--reference",required=True);p.add_argument("--seed",type=int,default=3601)
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args();run(a.out,a.models,a.reference,a.seed,a.workers)
