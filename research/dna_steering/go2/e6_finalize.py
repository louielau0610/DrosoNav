"""Freeze the E6 study before confirmation and collect completed-artifact facts."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .e6_control import ROOT, E5, METHODS
from .e4_probe import CALIBRATION
from .e5_recruitment import worlds
from ..statistics import interval


def freeze():
    out=ROOT/"go2_e6_frozen_study_20261104_01"
    out.mkdir(exist_ok=False)
    sources={s:ROOT/("go2_e6_aggregated_models_20261104_01" if s<3603 else "go2_e6_aggregated_extra_models_20261104_01") for s in range(3601,3606)}
    provenance=[]
    for method in METHODS:
        dest=out/"models"/method;dest.mkdir(parents=True)
        for seed,source in sources.items():
            file=source/"models"/method/f"{seed}.npz"
            (dest/file.name).write_bytes(file.read_bytes())
            provenance.append(dict(method=method,seed=seed,source=str(file.relative_to(ROOT.parent))))
    code=out/"source";code.mkdir()
    for file in Path(__file__).parent.glob("e6_*.py"):
        (code/file.name).write_bytes(file.read_bytes())
    (out/"e6_protocol.md").write_bytes((Path(__file__).resolve().parents[3]/"docs/archive/stages/e6/e6_protocol.md").read_bytes())
    (out/"calibration.json").write_bytes(CALIBRATION.read_bytes())
    study=dict(confirmation_world_seed=1343301,base_worlds=32,model_seeds=list(range(3601,3606)),
        methods=list(METHODS)+["e5_current","e5_long","heuristic"],episodes=2240,
        model_provenance=provenance,frozen_e5_reference=str(E5.relative_to(ROOT.parent)),
        final_updates=600,shared_onpolicy_within_seed_only=True,
        primary_pairs=[["hold_action","closed_action"],["hold_eta","closed_eta"],["closed_action","closed_eta"]],
        primary_metrics=["excess_fault_heading_iae","recovery_heading_iae"],
        primary_confidence=1-.05/6,other_confidence=.95,
        no_noninferiority_claim_without_margin=True,confirmation_not_yet_opened=True,
        guard_branch="development only; no joint positive signal, not extended",
        privileged_withdrawal="development causal diagnosis only, not deployable")
    (out/"study_protocol.json").write_text(json.dumps(study,indent=2),encoding="utf-8")
    print(f"Frozen {len(provenance)} E6 heads; confirmation 1343301 remains unopened",flush=True)


def facts():
    out=ROOT/"go2_e6_final_analysis_20261104_01"
    out.mkdir(exist_ok=False)
    labels=[ROOT/"go2_e6_initial_labels_20261104_01"]+[ROOT/f"go2_e6_onpolicy_{s}_20261104_{'01' if s<3603 else '02'}" for s in range(3601,3606)]
    records=[]
    for folder in labels:
        c=json.loads((folder/"complete.json").read_text())
        a=pd.read_csv(folder/"anchors.csv")
        source_seconds=float((a.groupby(["base_id","hidden"]).time.max()+1.02).sum())
        records.append(dict(batch=folder.name,kind="training_branches",**c,source_simulated_seconds=source_seconds))
    folder=ROOT/"go2_e6_information_20261104_01"
    c=json.loads((folder/"complete.json").read_text())
    case=[worlds(1342204,16)[i] for i in (0,3,5,6,8,11,13,14)]
    source_seconds=sum(round((w["release"]+.7)/.1)*.1+1.02 for w in case)
    records.append(dict(batch=folder.name,kind="offline_information",**c,source_simulated_seconds=source_seconds))
    evaluations=["go2_e6_initial_dev_20261104_02","go2_e6_aggregated_dev_20261104_02",
        "go2_e6_guard_dev_20261104_01","go2_e6_withdrawal_diagnostic_20261104_01",
        "go2_e6_confirmation_20261104_01"]
    for name in evaluations:
        records.append(dict(batch=name,kind="continuous",**json.loads((ROOT/name/"complete.json").read_text())))
    pd.DataFrame(records).to_csv(out/"completed_budget.csv",index=False)
    oracle_rows=[]
    for directory in labels:
        anchors=pd.read_csv(directory/"anchors.csv")
        for base,g in anchors.groupby("base_id"):
            with np.load(directory/"branches"/f"{base:03d}.npz") as z:
                for r in g.to_dict("records"):
                    for label in ("hold","closed"):
                        c=z[r["tag"]+"_"+label]
                        feasible=c[:,2]<=c[0,2]
                        selected=int(np.argmin(np.where(feasible,c[:,1],np.inf)))
                        oracle_rows.append(dict(batch=directory.name,base_id=base,anchor=r["anchor"],hidden=r["hidden"],
                            label=label,feasible_candidates=int(feasible.sum()),
                            feasible_heading_gain=float(c[0,1]-c[selected,1]),
                            feasible_speed_gain=float(c[0,2]-c[selected,2])))
    pd.DataFrame(oracle_rows).to_csv(out/"oracle_feasibility.csv",index=False)
    info=pd.read_csv(folder/"information_value.csv")
    pivot=info.groupby(["base_id","label"]).information_value.mean().unstack("label")
    delta=(pivot.hold-pivot.closed).to_numpy()[None]
    ci=interval(delta)
    train_files=["go2_e6_initial_models_20261104_02","go2_e6_initial_extra_models_20261104_01",
        "go2_e6_aggregated_models_20261104_01","go2_e6_aggregated_extra_models_20261104_01","go2_e6_guard_models_20261104_01"]
    fits=pd.concat([pd.read_csv(ROOT/n/"training.csv").assign(batch=n) for n in train_files])
    fits.to_csv(out/"completed_training.csv",index=False)
    totals=dict(saved_research_branches=sum(r.get("branches",0) for r in records),
        saved_continuous_episodes=sum(r.get("episodes",0) for r in records),
        saved_source_runs=sum(r.get("source_runs",0) for r in records),
        saved_research_falls=sum(r.get("falls",0) for r in records),
        saved_simulated_seconds=sum(r.get("branch_simulated_seconds",0)+r.get("source_simulated_seconds",0)+r.get("simulated_seconds",0) for r in records),
        successful_fitted_heads=len(fits),updates_per_final_head=600,
        separately_counted_validation=dict(complete_episodes=2,source_runs=1,branches=2),
        separately_counted_cost_pilot=dict(complete_episodes=1),
        interrupted_unsaved_computation="Not precisely recoverable; excluded from saved-completed totals",
        information_value_hold=float(pivot.hold.mean()),information_value_closed=float(pivot.closed.mean()),
        information_value_difference=float(delta.mean()),information_value_difference_95=ci,
        information_base_worlds=len(pivot),information_cloned_states=len(info)//2)
    (out/"facts.json").write_text(json.dumps(totals,indent=2),encoding="utf-8")
    print(json.dumps(totals,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["freeze","facts"])
    a=p.parse_args();{"freeze":freeze,"facts":facts}[a.command]()
