"""Validate bounded other-leg replacement predictions with actual paired physics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .identification import source_run, profiles, branch, save, MODES, SLICES
from .identification_analysis import task_vector


def run(out):
    torch.set_num_threads(1)
    plans=json.loads((out/"analysis/replacement_plans.json").read_text())
    dest=out/"replacement";dest.mkdir(exist_ok=False);rows=[];counts=0
    for seed in (801,802,803):
        for profile in profiles(seed):
            selected=[r for r in plans if r["seed"]==seed and r["profile"]==profile["id"]]
            plant,policy,anchors,tape,_,_=source_run("functional_memory",seed,profile,"nominal")
            archive=[];labels=[];baselines={}
            nominal=np.load(out/"raw"/f"functional_memory_{seed}_p{profile['id']}_matched_nominal.npz")
            ti=int(np.argmin(abs(nominal["times"]-.12)))
            for plan in selected:
                ai=next(i for i,a in enumerate(anchors) if abs(a["t"]-plan["anchor"])<1e-8)
                anchor=anchors[ai];pair=[]
                for mi,mode in enumerate(MODES):
                    key=(ai,mode)
                    if key not in baselines:
                        baselines[key]=branch(plant,policy,anchor,profile,"FL_slip",tape,mode,np.zeros((4,2)),0.)[0]
                        counts+=1
                    base=baselines[key]
                    direction=np.zeros(8);direction[plan["target_j"]]=plan["sign"]
                    weak,ts,_=branch(plant,policy,anchor,profile,"FL_slip",tape,mode,direction.reshape(4,2),.02)
                    replacement,_,_=branch(plant,policy,anchor,profile,"FL_slip",tape,mode,np.asarray(plan["delta"]).reshape(4,2),1.)
                    counts+=2;pair.append([base,weak,replacement])
                    target_index=1+2*plan["target_j"]+(0 if plan["sign"]==1 else 1)
                    target=task_vector(nominal["frames"][ai,mi,target_index,ti]-nominal["frames"][ai,mi,0,ti])
                    actual_weak=task_vector(weak[ti]-base[ti]);actual_replacement=task_vector(replacement[ti]-base[ti])
                    norm=float(np.linalg.norm(target));resolved=norm>1e-6
                    rows.append(dict(seed=seed,profile=profile["id"],anchor=anchor["t"],mode=mode,
                        target_j=plan["target_j"],sign=plan["sign"],target_norm=norm,resolved=resolved,
                        weak_relative_error=float(np.linalg.norm(actual_weak-target)/norm) if resolved else None,
                        replacement_relative_error=float(np.linalg.norm(actual_replacement-target)/norm) if resolved else None,
                        predicted_relative_error=plan["predicted_residual"]/norm if resolved else None,
                        target_vx=float(target[0]),weak_vx=float(actual_weak[0]),replacement_vx=float(actual_replacement[0]),
                        target_yaw_rate=float(target[2]/np.hypot(.1934,.142)),
                        replacement_yaw_rate=float(actual_replacement[2]/np.hypot(.1934,.142)),
                        replacement_height_min=float(replacement[:,SLICES["height"]].min()),
                        replacement_tilt_max=float(np.abs(replacement[:,SLICES["rpy"]][:,:2]).max()),
                        allocation_l2=float(np.linalg.norm(plan["delta"]))))
                archive.append(pair);labels.append({k:plan[k] for k in ("anchor","target_j","sign","delta")})
            np.savez_compressed(dest/f"functional_memory_{seed}_p{profile['id']}.npz",frames=np.asarray(archive),times=ts)
            save(dest/f"functional_memory_{seed}_p{profile['id']}.json",labels)
            print(f"replacement {seed}/p{profile['id']}: {len(selected)} fixed targets",flush=True)
    pd.DataFrame(rows).to_csv(dest/"metrics.csv",index=False)
    save(dest/"counts.json",dict(plans=len(plans),physical_branches=counts,source_reruns=12,
        stage="post-identification bounded linear prediction validation, not policy training or tuning"))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);args=p.parse_args();run(args.output)


if __name__=="__main__":main()
