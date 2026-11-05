"""Small offline hidden-efficacy diagnostic under subsequent causal feedback."""
import argparse
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .e4_world import TransientFaultPlant, scheduled_faults
from .e5_recruitment import worlds
from .e6_control import actor_for
from .e6_train import collect_anchors, branch_cost


def worker(task):
    w, model_root, seed, method = task
    plant = TransientFaultPlant([])
    actor = actor_for(method,seed,model_root)
    rows=[]
    for anchor in collect_anchors(plant,actor,w,0)[:2]:
        for hidden in (0,1):
            # Same physical, estimator and own-action history for both hidden hypotheses.
            plant.faults = scheduled_faults(w,bool(hidden),static=True)
            for label,pulse in (("hold",1.2),("closed",.1)):
                for action in range(33):
                    c=branch_cost(plant,anchor,w,action,pulse)
                    rows.append(dict(base_id=w["base_id"],anchor=anchor["index"],hidden=hidden,
                        label=label,action=action,mode=w["mode"],family=w["family"],
                        loss=c[0],heading_iae=c[1],speed_iae=c[2],fall=c[3],observed_seconds=c[4]))
    return rows


def probe(out,model_root,seed=3601,world_seed=1342204,method="closed_action",workers=8):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    # Eight selected conditions include all four legs, signs and both task families.
    cases=[worlds(world_seed,16)[i] for i in (0,3,5,6,8,11,13,14)]
    protocol=dict(world_seed=world_seed,base_worlds=8,model_seed=seed,method=method,
        model_root=str(model_root),anchors_per_world=2,equal_hidden_prior=True,
        hidden_hypotheses="healthy / designated single-leg efficacy loss, fixed through branch",
        cloned_physics_and_actor_state=True,privileged_actor_inputs=False,
        interpretation="Offline initial-action value with subsequent causal feedback; does not establish natural-history identifiability.")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    rows=[];started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(worker,[(w,str(model_root),seed,method) for w in cases]):
            rows.extend(batch)
            print(f"E6 information {len(rows)}/2112; {time.perf_counter()-started:.1f}s",flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/"branches.csv",index=False)
    values=[]
    for (base,anchor,label),g in frame.groupby(["base_id","anchor","label"]):
        cost=g.pivot(index="hidden",columns="action",values="loss").to_numpy()
        common=int(cost.mean(0).argmin());best=cost.argmin(1)
        values.append(dict(base_id=base,anchor=anchor,label=label,mode=g.iloc[0]["mode"],
            family=g.iloc[0]["family"],information_value=float(cost[:,common].mean()-cost[np.arange(2),best].mean()),
            common_action=common,healthy_best=int(best[0]),damaged_best=int(best[1]),same_best=bool(best[0]==best[1])))
    pd.DataFrame(values).to_csv(out/"information_value.csv",index=False)
    (out/"complete.json").write_text(json.dumps(dict(branches=len(frame),falls=int(frame.fall.sum()),
        branch_simulated_seconds=float(frame.observed_seconds.sum()),source_runs=8,
        wall_seconds=time.perf_counter()-started),indent=2),encoding="utf-8")
    print(pd.DataFrame(values).groupby("label")[["information_value","same_best"]].mean().to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True);p.add_argument("--models",required=True)
    p.add_argument("--seed",type=int,default=3601);p.add_argument("--world-seed",type=int,default=1342204)
    p.add_argument("--method",default="closed_action");p.add_argument("--workers",type=int,default=8)
    a=p.parse_args();probe(a.out,a.models,a.seed,a.world_seed,a.method,a.workers)
