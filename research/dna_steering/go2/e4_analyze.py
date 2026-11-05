"""Read-only E4 stage analysis; derived outputs never select or train a controller."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .e4_history import load_dataset, METHODS, SEEDS


def world_interval(frame, field):
    values = frame.groupby("base_id")[field].mean().to_numpy()
    rng = np.random.default_rng(1144901)
    means = values[rng.integers(len(values), size=(10000,len(values)))].mean(1)
    lo, hi = np.quantile(means,[.025,.975])
    return dict(mean=float(values.mean()),low=float(lo),high=float(hi))


def prediction_quality(model_root, train_path, dev_path):
    rows=[]
    for split,path in (("train",train_path),("development",dev_path)):
        _,features,cost=load_dataset(path)
        target=cost[:,:,0]-cost[:,0:1,0]
        for method in METHODS:
            for seed in SEEDS:
                with np.load(model_root/"models"/method/f"{seed}.npz") as z:
                    x=(features[method]-z["mean"])/z["std"]
                    prediction=(np.tanh(x@z["w1"].T+z["b1"])@z["w2"].T+z["b2"])*float(z["scale"])
                rows.append(dict(method=method,seed=seed,split=split,
                    rmse=float(np.sqrt(np.mean((prediction-target)**2))),
                    zero_predictor_rmse=float(np.sqrt(np.mean(target**2))),
                    oracle_action_accuracy=float((prediction.argmin(1)==cost[:,:,0].argmin(1)).mean())))
    return pd.DataFrame(rows)


def analyze(root):
    root=Path(root)
    output=root/"go2_e4_stage_report_20261104_01"
    output.mkdir(exist_ok=True)
    batches=["go2_e4_information_probe_20261104_01","go2_e4_information_probe_20261104_02",
             "go2_e4_history_train_20261104_01","go2_e4_history_dev_20261104_01"]
    budget=[]
    interval_rows=[]
    for name in batches:
        path=root/name
        done=json.loads((path/"complete.json").read_text())
        protocol=json.loads((path/"protocol.json").read_text())
        worlds=json.loads((path/"worlds.json").read_text())
        multiplier=2 if name.startswith("go2_e4_history") else 1
        source_seconds=multiplier*sum(max(w["anchor_times"])+.02 for w in worlds)
        budget.append(dict(batch=name,branches=done["branches"],falls=done["branch_falls"],
            source_runs=len(worlds)*multiplier,source_task_seconds=source_seconds,
            standing_seconds=len(worlds)*multiplier,
            branch_seconds=done["branches"]*1.5,validation_branches=done["validation_extra_branches"],
            validation_seconds=done["validation_extra_branches"]*1.5,
            snapshot_difference=done["continuation_max_qpos_difference"]))
        if "information_probe" in name:
            f=pd.read_csv(path/"information_value.csv")
            for field in ("information_value","heading_benefit","speed_benefit"):
                interval_rows.append(dict(batch=name,metric=field,**world_interval(f,field)))
    pd.DataFrame(budget).to_csv(output/"physical_budget.csv",index=False)
    pd.DataFrame(interval_rows).to_csv(output/"information_intervals_descriptive.csv",index=False)
    models=root/"go2_e4_history_predictors_20261104_01"
    quality=prediction_quality(models,root/batches[2],root/batches[3])
    quality.to_csv(output/"prediction_quality.csv",index=False)
    selected=pd.read_csv(models/"selections.csv")
    seed_summary=selected.groupby(["method","seed"])[["loss","heading_iae","speed_iae","regret","nominal_loss","oracle_loss"]].mean()
    seed_summary.to_csv(output/"history_by_seed.csv")
    summary=selected.groupby("method")[["loss","heading_iae","speed_iae","regret","nominal_loss","oracle_loss"]].mean()
    summary["captured_candidate_improvement_fraction"]=(summary.nominal_loss-summary.loss)/(summary.nominal_loss-summary.oracle_loss)
    summary.to_csv(output/"history_summary.csv")
    distance=pd.read_csv(models/"natural_state_distances.csv")
    diagnostic=distance.standardized_observation_rms_distance
    # Illustrative near-state subset only; threshold is post hoc and is not used to tune models.
    near=distance[diagnostic<=.10][["base_id","anchor"]]
    selected.merge(near,on=["base_id","anchor"]).groupby("method")[["loss","heading_iae","speed_iae","regret"]].mean().to_csv(output/"near_states_posthoc.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    info=pd.DataFrame(interval_rows)
    points=info[info.metric=="heading_benefit"]
    axes[0].bar([0,1],points["mean"],color=["#9eb6c7","#417b9e"])
    axes[0].errorbar([0,1],points["mean"],yerr=[points["mean"]-points.low,points.high-points["mean"]],fmt="none",color="black",capsize=4)
    axes[0].axhline(.002,color="#ba6553",ls="--",label="Prespecified reference 0.002")
    axes[0].set_xticks([0,1],["0.10 / 0.10 s","0.25 / 0.30 s"])
    axes[0].set_ylabel("Heading IAE benefit (rad s)")
    axes[0].set_title("Cloned-state information value; descriptive 95% CI")
    axes[0].legend(fontsize=8)
    for i,method in enumerate(METHODS):
        y=seed_summary.loc[method].regret.to_numpy()
        axes[1].scatter(np.full(len(y),i),y,s=24,color="#315d7c")
        axes[1].plot([i-.20,i+.20],[y.mean(),y.mean()],color="black")
    axes[1].set_xticks(range(4),["Current","+ last action","+ 0.64s window","+ tracker"],rotation=15)
    axes[1].set_ylabel("Candidate-selection regret")
    axes[1].set_title("Independent development; five model seeds")
    fig.savefig(output/"e4_stage_results.png",dpi=180)
    plt.close(fig)
    b=pd.DataFrame(budget)
    status=dict(status="stage_A_B_complete_no_go_for_full_TER_adaptation",
        physical_branches=int(b.branches.sum()),validation_branches=int(b.validation_branches.sum()),
        source_runs=int(b.source_runs.sum()),falls=int(b.falls.sum()),predictors=20,
        formal_confirmation_opened=False,
        simulated_seconds=float(b[["source_task_seconds","standing_seconds","branch_seconds","validation_seconds"]].to_numpy().sum()),
        near_state_pairs_posthoc=int(len(near)),state_pairs=int(len(distance)),
        median_state_distance=float(diagnostic.median()),
        conclusion="Small local information value; no stable history-based action-selection advantage at this budget. Not a proof of no history value.")
    (output/"final_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    print(json.dumps(status,indent=2),flush=True)
    print(quality.groupby(["method","split"])[["rmse","zero_predictor_rmse","oracle_action_accuracy"]].mean().to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",default="research/dna_steering/results")
    analyze(parser.parse_args().root)
