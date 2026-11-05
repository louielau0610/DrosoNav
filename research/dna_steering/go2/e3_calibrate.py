"""Fit one shared phase/action residual model from new healthy physical rollouts."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .e2_world import CausalEfficacyTracker
from .e3_adaptation import make_actor
from .e3_identifier import FEATURE_NAMES, phase_features, center_residual, nominal_prediction
from .e3_run import DEFAULT_MODELS
from .e3_world import e3_worlds, e3_rollout

SOURCES = ("ter_e2_frozen", "functional_ff", "functional_pooled_memory", "teacher_adaptive")


def calibration_rows(trace):
    """Replay only own historical commands to reconstruct causal predictor state."""
    tracker = CausalEfficacyTracker()
    features, residuals = [], []
    for i, time in enumerate(trace["time"]):
        obs = (trace["global_obs"][i:i+1], trace["local_obs"][i:i+1])
        if time >= 0.84 and trace["valid"][i]:
            features.append(phase_features(tracker, obs))
            residuals.append(obs[1][0, :, 0] - tracker.prev_q_exp)
        tracker.record_command(obs, trace["raw_activity"][i])
    return np.asarray(features), np.asarray(residuals)


def collect_nominal(args):
    split, method, case, model_root, out = args
    actor = make_actor(method, model_root, 3301)
    metrics, trace = e3_rollout(actor, case)
    dest = Path(out) / "traces" / split / method
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / f'{case["id"]}.npz',
                        **{k: v for k, v in trace.items() if k != "resolved_events"})
    features, residual = calibration_rows(trace)
    return dict(split=split, method=method, case_id=case["id"], fall=metrics["fall"],
                features=features, residual=residual)


def calibrate(out, model_root=DEFAULT_MODELS, workers=2):
    """One fixed ridge fit: 8 train bases, 8 held-out bases, four source policies."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    worlds = {
        "train": [c for c in e3_worlds(1042101, 8, balanced=True) if c["condition"] == "nominal"],
        "heldout": [c for c in e3_worlds(1042102, 8, balanced=True) if c["condition"] == "nominal"],
    }
    protocol = dict(train_seed=1042101, heldout_seed=1042102, source_model_seed=3301,
                    source_methods=SOURCES, source_models=str(Path(model_root).resolve()),
                    features=FEATURE_NAMES, ridge=0.001, warmup_seconds=0.84,
                    fit_scope="healthy training trajectories only; one fixed fit, no parameter search",
                    learned_coefficients=20, confirmation_generated=False)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (out / "worlds.json").write_text(json.dumps(worlds, indent=2), encoding="utf-8")
    tasks = [(split, method, case, str(model_root), str(out)) for split, cases in worlds.items()
             for method in SOURCES for case in cases]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(collect_nominal, tasks))
    x = np.concatenate([r["features"].reshape(-1, 20) for r in rows if r["split"] == "train"])
    y = np.concatenate([r["residual"].reshape(-1) for r in rows if r["split"] == "train"])
    scale = np.maximum(np.sqrt(np.mean(x ** 2, axis=0)), 0.01)
    z = x / scale
    penalty = np.eye(20) * protocol["ridge"]
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(z.T @ z / len(z) + penalty, z.T @ y / len(z))
    model = dict(features=FEATURE_NAMES, feature_scale=scale.tolist(), coefficients=coefficients.tolist(),
                 training_leg_samples=len(y), learned_coefficients=20, protocol=protocol)
    (out / "calibration.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    summaries = []
    for row in rows:
        raw = center_residual(row["residual"])
        corrected = center_residual(row["residual"] - nominal_prediction(model, row["features"]))
        summaries.append(dict(split=row["split"], method=row["method"], case_id=row["case_id"],
                              fall=row["fall"], raw_rmse=float(np.sqrt(np.mean(raw ** 2))),
                              corrected_rmse=float(np.sqrt(np.mean(corrected ** 2))),
                              raw_over_deadzone=float(np.mean(np.abs(raw) > 0.105)),
                              corrected_over_deadzone=float(np.mean(np.abs(corrected) > 0.105))))
    frame = pd.DataFrame(summaries)
    frame.to_csv(out / "calibration_by_episode.csv", index=False)
    frame.groupby(["split", "method"]).mean(numeric_only=True).to_csv(out / "calibration_summary.csv")
    (out / "complete.json").write_text(json.dumps(dict(episodes=len(rows), training_leg_samples=len(y),
                                                       confirmation_generated=False), indent=2), encoding="utf-8")
    print(frame.groupby("split")[["raw_rmse", "corrected_rmse"]].mean().to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    calibrate(args.out, args.model_root, args.workers)


if __name__ == "__main__":
    main()
