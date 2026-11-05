"""E3 frozen-policy pilot, finite controller adaptation on 1042101, and evaluation on 1042201 / 1043301."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .e3_adaptation import (
    ADAPTED_METHODS,
    ALL_E3_METHODS,
    CALIBRATED_METHODS,
    METHODS,
    adapt_e3_models,
    make_actor,
    matched_recovery_config,
    recovery_config,
)
from .e3_world import e3_worlds, e3_rollout
from .e3_metrics import paired_aftereffects, transient_metrics, recovery_evidence_budget

DEFAULT_MODELS = Path(__file__).resolve().parent.parent / "results/go2_e2_adaptation_20261104_01/formal/models"


def _fault_role_label(case):
    if case["condition"] == "nominal":
        return "nominal"
    leg = int(case["window"]["leg"])
    side = 1.0 if leg in (0, 1) else -1.0
    heading1 = float(case["events"][0]["heading"])
    # Positive heading turn is left (+yaw); left legs (0,1, side=+1) are inner pivot legs
    first_role = "inner" if (side * heading1 > 0) else "outer"
    return f"{case['family']}_{first_role}"


def evaluate_group(args):
    method, seed, cases, model_root, out, calibration_path, adapted_root = args
    rows = []
    nominal_trace = None
    for case in cases:  # nominal always first for each base world
        actor = make_actor(
            method,
            model_root,
            seed,
            calibration_path=calibration_path,
            adapted_root=adapted_root,
        )
        started = time.perf_counter()
        metrics, trace = e3_rollout(actor, case)
        elapsed = time.perf_counter() - started
        if case["condition"] == "nominal":
            nominal_trace = trace
        metrics.update(paired_aftereffects(trace, nominal_trace, case))
        rows.append(dict(
            method=method,
            seed=seed,
            case_id=case["id"],
            base_id=case["base_id"],
            family=case.get("family", "unknown"),
            role_family=_fault_role_label(case),
            condition=case["condition"],
            elapsed_seconds=elapsed,
            **metrics,
        ))
        dest = Path(out) / "traces" / method / str(seed)
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest / f'{case["id"]}.npz',
                            **{k: v for k, v in trace.items() if k != "resolved_events"})
    print(f"E3 eval {method}/{seed}/{cases[0]['base_id']}: {len(rows)} episodes", flush=True)
    return rows


def analyze(out, refresh=False):
    out = Path(out)
    frame = pd.read_csv(out / "episodes.csv")
    worlds = {c["id"]: c for c in json.loads((out / "worlds.json").read_text(encoding="utf-8"))}
    if "role_family" not in frame.columns:
        frame["family"] = [worlds[cid].get("family", "unknown") for cid in frame["case_id"]]
        frame["role_family"] = [_fault_role_label(worlds[cid]) for cid in frame["case_id"]]
    if refresh:
        updated = []
        for (method, seed, base_id), group in frame.groupby(["method", "seed", "base_id"]):
            directory = out / "traces" / method / str(seed)
            with np.load(directory / f"{base_id}_nominal.npz") as data:
                nominal = dict(data)
            for row in group.to_dict("records"):
                with np.load(directory / f"{row['case_id']}.npz") as data:
                    trace = dict(data)
                case = worlds[row["case_id"]]
                row["family"] = case.get("family", "unknown")
                row["role_family"] = _fault_role_label(case)
                row.update(transient_metrics(trace, case))
                row.update(paired_aftereffects(trace, nominal, case))
                updated.append(row)
        frame = pd.DataFrame(updated)
        frame.to_csv(out / "episodes.csv", index=False)

    metrics = [
        "response_cost", "pre_heading_iae", "pre_speed_iae",
        "fault_heading_iae", "fault_speed_iae", "recovery_heading_iae",
        "recovery_speed_iae", "fall", "id_delay", "id_censored", "id_preexisting_alarm",
        "recovery_eligible", "clear_before_release",
        "eta_recovery_delay", "eta_recovery_censored", "post_deficit_seconds",
        "pre_false_alarm_fraction", "nominal_false_alarm_fraction",
        "paired_post_yaw_difference_iae", "paired_post_healthy_activity_difference",
        "paired_tracking_recovery_delay", "paired_tracking_recovery_censored",
        "paired_post_observed_seconds", "elapsed_seconds",
    ]
    avail_metrics = [m for m in metrics if m in frame.columns]
    frame.groupby(["method", "condition"])[avail_metrics].mean().to_csv(out / "summary_by_condition.csv")
    frame[frame.condition != "nominal"].groupby("method")[avail_metrics].mean().to_csv(out / "summary_faults.csv")
    frame[frame.condition == "nominal"].groupby("method")[avail_metrics].mean().to_csv(out / "summary_nominal.csv")
    frame[frame.condition != "nominal"].groupby(["method", "seed"])[avail_metrics].mean().to_csv(out / "summary_by_seed.csv")
    if "role_family" in frame.columns:
        frame[frame.condition != "nominal"].groupby(["method", "role_family"])[avail_metrics].mean().to_csv(
            out / "summary_by_role.csv"
        )

    fault_frame = frame[frame.condition != "nominal"]
    pair_metrics = ["fault_heading_iae", "recovery_heading_iae", "fault_speed_iae", "recovery_speed_iae", "response_cost"]
    avail_pair_metrics = [m for m in pair_metrics if m in fault_frame.columns]
    pairs = fault_frame.pivot(index=["seed", "case_id", "base_id", "condition"], columns="method", values=avail_pair_metrics)

    if {"ter_e2_frozen", "ter_evidence_recovery"}.issubset(frame.method.unique()):
        benefits = {metric: pairs[metric]["ter_e2_frozen"] - pairs[metric]["ter_evidence_recovery"]
                    for metric in ("fault_heading_iae", "recovery_heading_iae", "response_cost")}
        pd.DataFrame(benefits).to_csv(out / "paired_recovery_benefits.csv")

    calibrated_pairs = []
    for candidate in (
        "ter_phase_calibrated",
        "ter_phase_gated",
        "ter_calibrated_matched",
        "ter_demand_frozen",
        "ter_calibrated_adapted",
        "ter_demand_adapted",
        "functional_pooled_adapted",
        "functional_ff_adapted",
    ):
        for ref in ("ter_e2_frozen", "ter_phase_calibrated", "functional_pooled_memory", "functional_ff"):
            if {ref, candidate}.issubset(fault_frame.method.unique()) and ref != candidate:
                benefits = {
                    metric: pairs[metric][ref] - pairs[metric][candidate]
                    for metric in avail_pair_metrics
                }
                compared = pd.DataFrame(benefits).reset_index()
                compared["reference"] = ref
                compared["candidate"] = candidate
                calibrated_pairs.append(compared)
    if calibrated_pairs:
        paired_df = pd.concat(calibrated_pairs, ignore_index=True)
        paired_df.to_csv(out / "paired_calibration_benefits.csv", index=False)
        paired_df.groupby(["reference", "candidate"])[avail_pair_metrics].agg(["mean", "std"]).to_csv(
            out / "paired_benefits_summary.csv"
        )

    # This bound assumes a constant per-update coefficient. Matched recovery has
    # variable excitation-weighted rates and prior relaxation; do not apply it there.
    gated_mask = frame.method.isin(("ter_phase_gated", "teacher_phase_gated", "ter_phase_fast_recovery"))
    if gated_mask.any():
        config = json.loads((out / "protocol.json").read_text(encoding="utf-8"))["recovery_config"]
        matched_cfg = matched_recovery_config()
        evidence_rows = []
        for row in frame[(frame.condition != "nominal") & gated_mask].to_dict("records"):
            m_name = row["method"]
            rate = config["recovery_rate"] if m_name.endswith("gated") else 0.095
            with np.load(out / "traces" / m_name / str(row["seed"]) / f"{row['case_id']}.npz") as trace:
                evidence_rows.append(dict(
                    method=m_name,
                    seed=row["seed"],
                    case_id=row["case_id"],
                    condition=row["condition"],
                    **recovery_evidence_budget(trace, worlds[row["case_id"]], rate),
                ))
        pd.DataFrame(evidence_rows).to_csv(out / "recovery_evidence_budget.csv", index=False)
    return frame


def run_eval(
    out,
    model_root,
    base_count=8,
    seeds=(3301,),
    methods=METHODS,
    workers=2,
    ramp_seconds=0.0,
    world_seed=1042201,
    balanced=False,
    calibration_path=None,
    adapted_root=None,
    stage_label="E3 development pilot; no confirmatory inference",
    is_confirmation=False,
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    worlds = e3_worlds(world_seed, base_count, ramp_seconds, balanced=balanced)
    if calibration_path is not None:
        calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        calibration_path = out / "calibration.json"
        calibration_path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    protocol = dict(
        stage=stage_label,
        world_seed=world_seed,
        base_count=base_count,
        model_seeds=list(seeds),
        methods=list(methods),
        source_models=str(Path(model_root).resolve()),
        adapted_models=str(Path(adapted_root).resolve()) if adapted_root else None,
        source_budget=12,
        recovery_config=recovery_config(),
        matched_recovery_config=matched_recovery_config(),
        ramp_seconds=ramp_seconds,
        balanced=balanced,
        calibration_path=str(calibration_path) if calibration_path else None,
        confirmation_generated=bool(is_confirmation),
        training_performed=bool(adapted_root is not None),
        training_scope="finite adaptation on 1042101 only; calibration fitted on healthy 1042101",
        episodes_expected=len(worlds) * sum(1 if m.startswith("teacher_") else len(seeds) for m in methods),
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (out / "worlds.json").write_text(json.dumps(worlds, indent=2), encoding="utf-8")
    tasks = [
        (
            method,
            seed,
            worlds[j:j + 4],
            str(model_root),
            str(out),
            str(calibration_path) if calibration_path else None,
            str(adapted_root) if adapted_root else None,
        )
        for method in methods
        for seed in (seeds[:1] if method.startswith("teacher_") else seeds)
        for j in range(0, len(worlds), 4)
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(evaluate_group, tasks):
            rows.extend(group)
            pd.DataFrame(rows).to_csv(out / "episodes.csv", index=False)
    analyze(out)
    status = "confirmation_complete" if is_confirmation else "pilot_complete"
    (out / "complete.json").write_text(
        json.dumps(dict(episodes=len(rows), status=status, confirmation_generated=bool(is_confirmation)), indent=2),
        encoding="utf-8",
    )


def pilot(out, model_root, base_count=2, seeds=(3301,), methods=METHODS, workers=2, ramp_seconds=0.0,
          world_seed=1041101, balanced=False, calibration_path=None, adapted_root=None):
    return run_eval(
        out=out,
        model_root=model_root,
        base_count=base_count,
        seeds=seeds,
        methods=methods,
        workers=workers,
        ramp_seconds=ramp_seconds,
        world_seed=world_seed,
        balanced=balanced,
        calibration_path=calibration_path,
        adapted_root=adapted_root,
        stage_label="E3 development pilot; no confirmatory inference",
        is_confirmation=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pilot", "confirm", "adapt", "analyze"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--adapted-root", type=Path)
    parser.add_argument("--base-count", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3301, 3302, 3303, 3304, 3305])
    parser.add_argument("--methods", nargs="+", choices=ALL_E3_METHODS, default=list(METHODS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ramp-seconds", type=float, default=0.0)
    parser.add_argument("--world-seed", type=int, default=1042201)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--updates-stage1", type=int, default=300)
    parser.add_argument("--updates-dagger", type=int, default=300)
    parser.add_argument("--es-candidates", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.command == "adapt":
        if args.calibration is None:
            parser.error("adapt requires --calibration from healthy training data")
        adapt_methods = [m for m in args.methods if m in ADAPTED_METHODS] or [
            "ter_calibrated_adapted",
            "ter_demand_adapted",
            "functional_pooled_adapted",
            "functional_ff_adapted",
        ]
        adapt_e3_models(
            out=args.out,
            model_root=args.model_root,
            calibration_path=args.calibration,
            seeds=args.seeds,
            methods=adapt_methods,
            train_world_seed=args.world_seed,
            base_count=args.base_count,
            updates_stage1=args.updates_stage1,
            updates_dagger=args.updates_dagger,
            es_candidates=args.es_candidates,
            workers=args.workers,
            device=args.device,
        )
    elif args.command in ("pilot", "confirm"):
        need_cal = any(m in CALIBRATED_METHODS or m in ADAPTED_METHODS for m in args.methods)
        if need_cal and args.calibration is None:
            parser.error("calibrated or adapted methods require --calibration from healthy training data")
        is_conf = args.command == "confirm"
        label = (
            "E3 independent confirmation evaluation; opened once after freezing protocol and adapted models"
            if is_conf
            else "E3 development evaluation; no confirmatory inference"
        )
        run_eval(
            out=args.out,
            model_root=args.model_root,
            base_count=args.base_count,
            seeds=args.seeds,
            methods=args.methods,
            workers=args.workers,
            ramp_seconds=args.ramp_seconds,
            world_seed=args.world_seed,
            balanced=args.balanced,
            calibration_path=args.calibration,
            adapted_root=args.adapted_root,
            stage_label=label,
            is_confirmation=is_conf,
        )
    else:
        analyze(args.out, refresh=True)


if __name__ == "__main__":
    main()
