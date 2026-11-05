"""Analysis of frozen E3 recovery/adaptation confirmation; no fitting or model selection."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

PRIMARY_PAIRS = (
    ("ter_original_adapted", "ter_calibrated_adapted"),
    ("functional_pooled_adapted", "ter_calibrated_adapted"),
    ("functional_ff_adapted", "ter_calibrated_adapted"),
)
SECONDARY_PAIRS = (
    ("ter_e2_frozen", "ter_original_adapted"),
    ("ter_e2_frozen", "ter_calibrated_matched"),
    ("ter_calibrated_matched", "ter_calibrated_adapted"),
    ("ter_calibrated_adapted", "ter_demand_adapted"),
    ("ter_calibrated_adapted_no_eta", "ter_calibrated_adapted"),
    ("ter_demand_adapted_no_eta", "ter_demand_adapted"),
    ("ter_demand_adapted_self_only", "ter_demand_adapted"),
    ("ter_original_adapted", "ter_original_adapted_matched"),
    ("ter_calibrated_adapted_raw_eta", "ter_calibrated_adapted"),
    ("functional_pooled_memory", "functional_pooled_adapted"),
    ("functional_ff", "functional_ff_adapted"),
)
METRICS = ("fault_heading_iae", "recovery_heading_iae", "fault_speed_iae", "recovery_speed_iae", "response_cost")


def paired_interval(frame, reference, candidate, metric, confidence=0.95):
    """Independent seed/world resampling; conditions remain nested within each world."""
    cluster = frame.groupby(["method", "seed", "base_id"])[metric].mean()
    a = cluster.loc[reference].unstack("base_id").sort_index().sort_index(axis=1)
    b = cluster.loc[candidate].unstack("base_id").reindex(index=a.index, columns=a.columns)
    delta = a.to_numpy() - b.to_numpy()
    rng = np.random.default_rng(1044901)
    s, w = delta.shape
    si = rng.integers(s, size=(10000, s))
    wi = rng.integers(w, size=(10000, w))
    samples = delta[si[:, :, None], wi[:, None, :]].mean((1, 2))
    lo, hi = np.quantile(samples, [(1-confidence)/2, (1+confidence)/2])
    return dict(reference=reference, candidate=candidate, metric=metric, confidence=confidence,
                reference_mean=float(a.to_numpy().mean()), candidate_mean=float(b.to_numpy().mean()),
                benefit=float(delta.mean()), low=float(lo), high=float(hi), seeds=s, base_worlds=w,
                seed_wins=int((delta.mean(1)>0).sum()), world_win_fraction=float((delta.mean(0)>0).mean()))


def representation_interaction(frame, metric):
    """Does new-estimator benefit depend on weights trained with that representation?"""
    clusters = frame.groupby(["method", "seed", "base_id"])[metric].mean()
    names = ("ter_calibrated_adapted_raw_eta", "ter_calibrated_adapted",
             "ter_original_adapted", "ter_original_adapted_matched")
    matrices = [clusters.loc[m].unstack("base_id").sort_index().sort_index(axis=1).to_numpy() for m in names]
    calibrated_gain = matrices[0] - matrices[1]
    original_gain = matrices[2] - matrices[3]
    delta = calibrated_gain - original_gain
    rng = np.random.default_rng(1044901)
    s,w = delta.shape
    si,wi = rng.integers(s,size=(10000,s)),rng.integers(w,size=(10000,w))
    values = delta[si[:,:,None],wi[:,None,:]].mean((1,2))
    low,high = np.quantile(values,[.025,.975])
    return dict(metric=metric, new_estimator_gain_with_new_weights=float(calibrated_gain.mean()),
                new_estimator_gain_with_original_weights=float(original_gain.mean()),
                interaction=float(delta.mean()),low=float(low),high=float(high),confidence=.95)


def fault_excess(frame):
    """Post hoc decomposition: fault minus same-controller, same-world nominal tracking."""
    keys = ["method", "seed", "base_id"]
    nominal = frame[frame.condition=="nominal"].set_index(keys)[list(METRICS)]
    fault = frame[frame.condition!="nominal"].copy()
    matched = nominal.reindex(pd.MultiIndex.from_frame(fault[keys]))
    for metric in METRICS:
        fault["excess_"+metric] = fault[metric].to_numpy()-matched[metric].to_numpy()
    return fault


def diagnostic_rows(out, frame, worlds):
    """All estimator attribution and repair times use labels only in evaluation."""
    rows = []
    for r in frame.to_dict("records"):
        case = worlds[r["case_id"]]
        onset, end, leg = (case["window"][k] for k in ("onset", "end", "leg"))
        channel = 0 if case["condition"] == "brake_loss" else 1
        with np.load(out / "traces" / r["method"] / str(r["seed"]) / f"{r['case_id']}.npz") as z:
            t, valid = z["time"], z["valid"].astype(bool)
            eta = z["eta_s"] if channel == 0 else z["eta_p"]
            score = eta[:, leg]
            active = (t >= onset + 0.30) & (t < end) & valid
            excited = active & (z["excitation"][:, leg, channel] > 0.17)
            post = (t >= end) & valid
            true_leg = np.argmin(eta, axis=1) == leg
            row = dict(method=r["method"], seed=r["seed"], base_id=r["base_id"],
                       case_id=r["case_id"], condition=r["condition"],
                       fault_localization_fraction=float(true_leg[active].mean()) if active.any() else np.nan,
                       fault_score_clear_excited_fraction=float((score[excited]>=0.82).mean()) if excited.any() else np.nan,
                       fault_excited_seconds=float(0.02*excited.sum()),
                       fault_score_mean=float(score[active].mean()) if active.any() else np.nan)
            for field in ("prior_relaxation_gate", "evidence_recovery_gate"):
                if field in z:
                    values = z[field][:, leg, channel]
                    row[f"{field}_fault_seconds"] = float(0.02*np.nansum(values[active]))
                    row[f"{field}_post_seconds"] = float(0.02*np.nansum(values[post]))
            rows.append(row)
    return pd.DataFrame(rows)


def common_stream_shift(out, worlds):
    """Replay two estimators on identical observations/commands: no closed-loop state confound."""
    from .e2_world import CausalEfficacyTracker
    from .e3_identifier import ExcitationMatchedCalibratedTracker
    calibration = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    rows = []
    for case in worlds.values():
        path = out / "traces/ter_e2_frozen/3301" / f"{case['id']}.npz"
        with np.load(path) as z:
            old, new = CausalEfficacyTracker(), ExcitationMatchedCalibratedTracker(calibration)
            a, b, selected = [], [], []
            for i, t in enumerate(z["time"]):
                obs = (z["global_obs"][i:i+1], z["local_obs"][i:i+1])
                a.append(np.stack(old.update_from_obs(obs), axis=-1))
                b.append(np.stack(new.update_from_obs(obs), axis=-1))
                selected.append(t>=0.84 and bool(z["valid"][i]))
                old.record_command(obs, z["raw_activity"][i])
                new.record_command(obs, z["raw_activity"][i])
            a, b = np.asarray(a)[selected], np.asarray(b)[selected]
            rows.append(dict(case_id=case["id"], condition=case["condition"],
                             score_mean_absolute_shift=float(np.abs(a-b).mean()),
                             old_any_deficit_fraction=float((a<.82).any((1,2)).mean()),
                             new_any_deficit_fraction=float((b<.82).any((1,2)).mean())))
    return pd.DataFrame(rows)


def plot_results(frame, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = ["ter_e2_frozen", "ter_original_adapted", "ter_calibrated_adapted",
               "ter_demand_adapted", "functional_pooled_adapted", "functional_ff_adapted"]
    labels = ["Frozen TER", "Adapted raw TER", "Adapted calibrated TER", "Demand TER",
              "Adapted pooled", "Adapted FF"]
    fault = frame[frame.condition!="nominal"]
    seeds = fault.groupby(["method", "seed"])[list(METRICS)].mean()
    fig, axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax, metric, title in zip(axes.flat, METRICS[:4],
        ["Fault heading IAE (rad s)","Recovery heading IAE (rad s)","Fault speed IAE (m)","Recovery speed IAE (m)"]):
        values = [seeds.loc[m][metric].to_numpy() for m in methods]
        ax.barh(np.arange(len(methods)),[v.mean() for v in values],color="#789cb7",alpha=.7)
        for i,v in enumerate(values):
            ax.scatter(v,np.full(len(v),i),s=18,c="#172d3c",zorder=3)
        ax.set_yticks(np.arange(len(methods)),labels)
        ax.invert_yaxis(); ax.set_title(title+"; lower is better"); ax.grid(axis="x",alpha=.2)
    fig.suptitle("E3 independent confirmation: bars = means; dots = five model seeds")
    fig.savefig(out/"control_comparison.png",dpi=180)
    plt.close(fig)


def analyze_study(out):
    out = Path(out)
    frame = pd.read_csv(out/"episodes.csv")
    worlds = {c["id"]:c for c in json.loads((out/"worlds.json").read_text(encoding="utf-8"))}
    frame["family"] = [worlds[c]["family"] for c in frame.case_id]
    frame["severity"] = [worlds[c]["faults"][0]["severity"] if worlds[c]["faults"] else 1.0 for c in frame.case_id]
    fault = frame[frame.condition!="nominal"]
    tables = []
    for ref,cand in PRIMARY_PAIRS + SECONDARY_PAIRS:
        for metric in METRICS:
            primary = (ref,cand) in PRIMARY_PAIRS and metric in METRICS[:2]
            row = paired_interval(fault,ref,cand,metric,1-.05/6 if primary else .95)
            row["primary"] = primary
            tables.append(row)
    pd.DataFrame(tables).to_csv(out/"study_paired_intervals.csv",index=False)
    pd.DataFrame([representation_interaction(fault,m) for m in METRICS]).to_csv(out/"representation_interaction.csv",index=False)
    excess = fault_excess(frame)
    excess.to_csv(out/"fault_excess.csv",index=False)
    excess_metrics = ["excess_"+m for m in METRICS]
    excess.groupby("method")[excess_metrics].mean().to_csv(out/"fault_excess_summary.csv")
    excess.groupby(["method","condition"])[excess_metrics].mean().to_csv(out/"fault_excess_by_condition.csv")
    pd.DataFrame([paired_interval(excess,a,b,m,.95) for a,b in PRIMARY_PAIRS for m in excess_metrics]).to_csv(
        out/"fault_excess_intervals_posthoc.csv",index=False)
    fault.groupby(["method","condition","severity"])[list(METRICS)+["fall"]].mean().to_csv(out/"study_by_severity.csv")
    fault.groupby(["method","role_family"])[list(METRICS)+["fall"]].mean().to_csv(out/"study_by_role.csv")
    fault.groupby(["method","seed"])[list(METRICS)+["fall"]].mean().to_csv(out/"study_by_seed.csv")
    diag = diagnostic_rows(out,frame,worlds)
    diag.to_csv(out/"estimator_diagnostics.csv",index=False)
    diag[diag.condition!="nominal"].groupby("method").mean(numeric_only=True).to_csv(out/"estimator_diagnostic_summary.csv")
    common_stream_shift(out,worlds).to_csv(out/"common_stream_score_shift.csv",index=False)
    plot_results(frame,out)
    (out/"study_analysis_complete.json").write_text(json.dumps(dict(episodes=len(frame),
        failures=int(frame.fall.sum()),primary_comparisons=6,selection_performed=False),indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    analyze_study(parser.parse_args().out)
