"""Consolidate E5 saved evidence without changing any model or control decision."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .e4_history import load_dataset
from .e5_recruitment import load_branches
from .e5_analysis import paired


def world_boot(values):
    values=np.asarray(values)
    rng=np.random.default_rng(1244901)
    samples=values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
    lo,hi=np.quantile(samples,[.025,.975])
    return float(values.mean()),float(lo),float(hi)


def analyze(root):
    root=Path(root);out=root/"go2_e5_final_analysis_20261104_01";out.mkdir(exist_ok=True)
    probe=root/"go2_e5_coordination_probe_20261104_01"
    table=pd.read_csv(probe/"library_oracles.csv")
    pivot=table.pivot_table(index=["base_id","anchor","hidden","pulse"],columns="library",values=["loss","heading_iae","speed_iae"])
    rows=[]
    for hidden in (0,1):
        for pulse in (.3,1.2):
            g=pivot.xs((hidden,pulse),level=("hidden","pulse"))
            for library in ("matched_union","full_union"):
                for metric in ("loss","heading_iae","speed_iae"):
                    delta=(g[metric,"axis"]-g[metric,library]).groupby("base_id").mean()
                    mean,low,high=world_boot(delta.to_numpy())
                    rows.append(dict(hidden=hidden,pulse=pulse,library=library,metric=metric,
                        benefit=mean,low=low,high=high,confidence=.95,analysis="development descriptive"))
    pd.DataFrame(rows).to_csv(out/"coordination_intervals.csv",index=False)
    # Post hoc Pareto check: heading can improve while speed cost is no greater than nominal.
    constrained=[]
    for w in json.loads((probe/"worlds.json").read_text()):
        with np.load(probe/"branches"/f"world_{w['base_id']:03d}.npz") as z:
            for anchor in range(2):
                for hidden in (0,1):
                    for pulse in (.3,1.2):
                        key=f"a{anchor}_z{hidden}_p{round(pulse*100):03d}"
                        costs=z[key+"_costs"];traces=z[key+"_traces"]
                        for name,upper in (("axis",17),("matched_union",25),("full_union",33)):
                            ids=np.flatnonzero(costs[:upper,2]<=costs[0,2]+1e-12)
                            best=int(ids[np.argmin(costs[ids,1])])
                            constrained.append(dict(base_id=w["base_id"],anchor=anchor,hidden=hidden,pulse=pulse,
                                library=name,action=best,heading_gain=float(costs[0,1]-costs[best,1]),
                                speed_gain=float(costs[0,2]-costs[best,2]),
                                max_tilt=float(np.nanmax(np.abs(traces[best,:,3:5])))))
    pd.DataFrame(constrained).to_csv(out/"speed_preserving_oracles_posthoc.csv",index=False)
    gap_rows=[]
    for name,loader in (("go2_e4_history_train_20261104_01",load_dataset),
                        ("go2_e4_history_dev_20261104_01",load_dataset),
                        ("go2_e5_coordination_train_20261104_01",load_branches),
                        ("go2_e5_coordination_dev_20261104_01",load_branches)):
        _,_,cost=loader(root/name);ordered=np.sort(cost[:,:,0],axis=1)
        gap=ordered[:,1]-ordered[:,0]
        gap_rows.append(dict(dataset=name,anchors=len(cost),candidates=cost.shape[1],
            median_best_second_gap=float(np.median(gap)),mean_gap=float(gap.mean()),
            fraction_gap_below_001=float((gap<.001).mean()),
            mean_nominal_to_oracle=float((cost[:,0,0]-cost[:,:,0].min(1)).mean())))
    pd.DataFrame(gap_rows).to_csv(out/"candidate_gaps.csv",index=False)
    budgets=[]
    for name in ("go2_e5_coordination_probe_20261104_01","go2_e5_coordination_train_20261104_01","go2_e5_coordination_dev_20261104_01"):
        p=root/name;d=json.loads((p/"complete.json").read_text());cases=json.loads((p/"worlds.json").read_text())
        factor=1 if "probe" in name else 2
        source=factor*sum(max(w["anchor_times"])+.02 for w in cases)
        budgets.append(dict(batch=name,branches=d["branches"],episodes=0,source_runs=d["source_runs"],
            falls=d["falls"],simulated_seconds=1.5*d["branches"]+source+d["source_runs"]))
    for name in ("go2_e5_continuous_dev_20261104_01","go2_e5_continuous_confirmation_20261104_01","go2_e5_teacher_reference_20261104_01","go2_e5_axis_intervention_20261104_01"):
        p=root/name;d=json.loads((p/"complete.json").read_text())
        budgets.append(dict(batch=name,branches=0,episodes=d["episodes"],source_runs=0,
            falls=d["falls"],simulated_seconds=7.4*d["episodes"]))
    budget=pd.DataFrame(budgets);budget.to_csv(out/"physical_budget.csv",index=False)
    full=pd.read_csv(root/"go2_e5_continuous_confirmation_20261104_01/episodes.csv")
    axis=pd.read_csv(root/"go2_e5_axis_intervention_20261104_01/episodes.csv")
    selected=full[full.method.isin(["current","routing"])&full.seed.isin([3501,3502])]
    joined=pd.concat([selected,axis],ignore_index=True)
    contrasts=[]
    for method in ("current","routing"):
        for metric in ("fault_heading_iae","recovery_heading_iae","fault_speed_iae","recovery_speed_iae"):
            result=paired(joined[joined.hidden==1],method+"_axis",method,metric)
            result["analysis"]="post hoc fixed-weight action-set intervention, not model selection"
            contrasts.append(result)
    pd.DataFrame(contrasts).to_csv(out/"axis_intervention_posthoc.csv",index=False)
    (out/"final_status.json").write_text(json.dumps(dict(status="complete",new_branches=int(budget.branches.sum()),
        continuous_episodes=int(budget.episodes.sum()),source_runs=int(budget.source_runs.sum()),falls=int(budget.falls.sum()),
        simulated_seconds=float(budget.simulated_seconds.sum()),e4_reuse_models=20,coordinated_decision_models=25,
        confirmation_seed=1243301,confirmation_opened_and_frozen=True),indent=2),encoding="utf-8")
    print(pd.DataFrame(rows).query("hidden==1 and pulse==1.2").to_string(index=False))
    print(pd.DataFrame(gap_rows).to_string(index=False))
    print(json.dumps(json.loads((out/"final_status.json").read_text()),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",default="research/dna_steering/results")
    analyze(p.parse_args().root)
