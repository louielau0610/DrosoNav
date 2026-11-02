"""Stage-separated execution. Test geometry is inaccessible until freeze."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import time
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from numba import types
from configuration import ROOT, CONFIG, MODES, parameters, write_json
from environment import generate_scenes, pack_scene, noise_stream
from simulation import episode, METRICS


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compile_worker():
    signature = (types.float64[::1], types.float64[:, ::1], types.int64,
                 types.float64, types.float64[::1], types.float64,
                 types.float64[::1], types.float64[::1],
                 types.boolean, types.boolean, types.boolean)
    episode.compile(signature)


def run_one(task):
    scene, mirror, condition, spec, weights, pars, split, revision, replay, diagnose = task
    packed = pack_scene(scene, mirror, condition)
    noise = noise_stream(scene)
    started = time.perf_counter()
    values, times, features, details = episode(
        packed, noise, MODES[spec["model"]], float(spec["threshold"]),
        np.asarray(spec.get("coefficients", np.zeros(8)), dtype=float),
        float(spec.get("width", 0.)), np.asarray(weights, dtype=float),
        np.asarray(pars, dtype=float), replay, not replay, diagnose)
    elapsed = time.perf_counter()-started
    row = {"split": split, "revision": revision, "base_id": scene["base_id"],
           "kind": scene["kind"], "mirror": mirror,
           "mirror_group": scene["base_id"], "condition": condition,
           "configuration": spec["model"], "threshold": spec["threshold"],
           "width": spec.get("width", 0.), "variant": spec.get("variant", ""),
           **dict(zip(METRICS, values.tolist())), "runtime_seconds": elapsed}
    if len(times):
        for column, name in enumerate(("preprocess", "module", "planner", "total")):
            row[name+"_median_ms"] = float(np.median(times[:, column])*1000)
            row[name+"_p95_ms"] = float(np.quantile(times[:, column], .95)*1000)
    else:
        for name in ("preprocess", "module", "planner", "total"):
            row[name+"_median_ms"] = row[name+"_p95_ms"] = 0.
    return row, times, features, details


def tasks_for(scenes, specs, weights, pars, split, revision, replay=False, diagnose=False):
    for spec in specs:
        for scene in scenes:
            for mirror in (0, 1):
                for condition in ("C", "D"):
                    yield (scene, mirror, condition, spec, weights, pars,
                           split, revision, replay, diagnose)


def execute(tasks, output, workers):
    """Append completed episodes; resume skips completed identity tuples."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = list(csv.DictReader(output.open(encoding="utf-8", newline=""))) if output.exists() else []
    def identity(row):
        return (str(row["base_id"]), str(row["mirror"]), row["condition"],
                row["configuration"], str(float(row["threshold"])),
                str(float(row["width"])), row["variant"])
    completed = {identity(row) for row in existing}
    pending = []
    for task in tasks:
        scene, mirror, condition, spec = task[:4]
        key = (str(scene["base_id"]), str(mirror), condition, spec["model"],
               str(float(spec["threshold"])), str(float(spec.get("width", 0.))),
               spec.get("variant", ""))
        if key not in completed:
            pending.append(task)
    results, timed, timing_models, timing_conditions = [], [], [], []
    if not pending:
        return existing, results, timed
    start = time.perf_counter()
    with output.open("a", encoding="utf-8", newline="") as file:
        writer = None
        with ProcessPoolExecutor(max_workers=workers, initializer=compile_worker) as pool:
            for done, result in enumerate(pool.map(run_one, pending, chunksize=4), 1):
                row, sample_times, features, details = result
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    if not existing:
                        writer.writeheader()
                writer.writerow(row)
                if len(features):
                    results.append((row, features, details))
                if len(sample_times):
                    timed.append(sample_times)
                    timing_models.append(np.full(len(sample_times), MODES[row["configuration"]]))
                    timing_conditions.append(np.full(len(sample_times), 0 if row["condition"] == "C" else 1))
                if done % 240 == 0 or done == len(pending):
                    file.flush()
                    print(f"{output.name}: {done}/{len(pending)} new episodes, "
                          f"{time.perf_counter()-start:.1f}s", flush=True)
    rows = list(csv.DictReader(output.open(encoding="utf-8", newline="")))
    if timed:
        np.savez_compressed(output.with_suffix(".timing.npz"), samples=np.concatenate(timed),
                            model=np.concatenate(timing_models), condition=np.concatenate(timing_conditions))
    return rows, results, timed


def summary(rows, danger_only=False):
    selected = [r for r in rows if not danger_only or float(r["nominal_danger"]) > 0]
    safe = [r for r in rows if float(r["nominal_safe"]) > 0]
    return {
        "episodes": len(rows), "nominal_safe_episodes": len(safe),
        "collision": float(np.mean([float(r["collision"]) for r in selected])) if selected else None,
        "false_slow": float(np.mean([float(r["false_slow"]) for r in safe])) if safe else None,
        "restricted_time": float(np.mean([float(r["restricted_time"]) for r in rows])),
        "timeout": float(np.mean([float(r["timeout"]) for r in rows])),
        "success": float(np.mean([float(r["success"]) for r in rows])),
    }


def prepare():
    if (ROOT/"config.json").exists():
        return
    write_json(ROOT/"config.json", CONFIG)
    shutil.copyfile(ROOT.parent/"mechanism_selection_20261028/experiment_plan.md", ROOT/"protocol.md")
    for split in ("development", "calibration"):
        count, seed = CONFIG["splits"][split]
        write_json(ROOT/f"scenes_{split}.json", generate_scenes(count, seed))
    import scipy, numba, matplotlib
    write_json(ROOT/"environment.json", {
        "python": sys.version.split()[0], "executable": sys.executable,
        "numpy": np.__version__, "scipy": scipy.__version__, "numba": numba.__version__,
        "matplotlib": matplotlib.__version__, "logical_cpus": os.cpu_count(),
        "data_origin": "Synthetic simulation under the user-authorized protocol.",
    })
    write_json(ROOT/"execution_status.json", {"stage": "prepared", "test_started": False})


def develop(config, revision, workers):
    write_json(ROOT/"execution_status.json", {"stage":"development_running",
                                            "revision":revision,"test_started":False})
    from checks import run_checks
    pars = parameters(config)
    check_results = run_checks(pars)
    output = ROOT/"development"/revision
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"checks.json", check_results)
    write_json(output/"config.json", config)
    scenes = read_json(ROOT/"scenes_development.json")
    aggregate, selection = [], []
    for wc in (1., 2.):
        for ws in (1., 2.):
            weights = [2., 1., wc, 1., ws, .2]
            spec = {"model": "B0", "threshold": 0., "variant": f"wc{wc:g}_ws{ws:g}"}
            rows, _, _ = execute(tasks_for(scenes, [spec], weights, pars,
                                           "development", revision, diagnose=True),
                                 output/f"episodes_wc{wc:g}_ws{ws:g}.csv", workers)
            item = {"weights": weights, "summary": summary(rows), "variant": spec["variant"]}
            selection.append(item)
            aggregate.extend(rows)
    best = min(selection, key=lambda x: (x["summary"]["collision"], x["summary"]["timeout"],
                                         x["summary"]["restricted_time"]))
    write_json(output/"weight_selection.json", {"candidates": selection, "selected": best})
    rows, _, _ = execute(tasks_for(scenes, [{"model":"B0","threshold":0.}], best["weights"], pars,
                                   "development", revision, replay=True),
                         output/"nominal_replay.csv", workers)
    diagnostics = {}
    best_rows = [r for r in aggregate if r["variant"] == best["variant"]]
    for condition in ("C", "D"):
        replay_safe = [r for r in rows if r["condition"] == condition and float(r["nominal_safe"])]
        active = sum(float(r["expansion_active_steps"]) for r in replay_safe)
        visible = sum(float(r["visible_steps"]) for r in replay_safe)
        selected_rows = [r for r in best_rows if r["condition"] == condition]
        steps = sum(float(r["steps"]) for r in selected_rows)
        diagnostics[condition] = {
            "nominal_safe_replay_visible_steps": visible,
            "harmless_expansion_active_fraction": active/visible if visible else None,
            "harmless_expansion_saturated_fraction": (
                sum(float(r["expansion_saturated_steps"]) for r in replay_safe)/visible if visible else None),
            "closed_loop_no_feasible_fraction": sum(float(r["no_feasible_steps"]) for r in selected_rows)/steps,
            "no_feasible_resolved_by_removing_uncertainty_fraction": (
                sum(float(r["no_feasible_without_inflation"]) for r in selected_rows)/steps),
            "selected_summary": summary(selected_rows),
        }
    write_json(output/"diagnostics.json", diagnostics)
    write_json(ROOT/"development_selection.json", {
        "revision": revision, "weights": best["weights"],
        "diagnostics": f"development/{revision}/diagnostics.json",
        "config": config, "reviewed": False,
    })
    print(json.dumps({"selection": best, "diagnostics": diagnostics}, ensure_ascii=False), flush=True)


def fit_b2(replays, output):
    offsets = np.cumsum([0]+[len(x) for _, x, _ in replays])
    np.savez_compressed(output/"replay_full.npz",
                        features=np.concatenate([x for _, x, _ in replays]),
                        details=np.concatenate([info for _, _, info in replays]),
                        offsets=offsets,
                        base_id=np.array([int(r["base_id"]) for r, _, _ in replays]),
                        mirror=np.array([int(r["mirror"]) for r, _, _ in replays]),
                        condition=np.array([r["condition"] for r, _, _ in replays]))
    features, labels, groups = [], [], []
    for row, x, info in replays:
        keep = info[:, 0] > 0
        features.append(x[keep]); labels.append(info[keep, 1])
        groups.extend([int(row["base_id"])]*int(keep.sum()))
    x, y, group = np.concatenate(features), np.concatenate(labels), np.array(groups)
    counts = np.bincount(group)
    sw = 1/counts[group]
    training, validation = group % 4 != 0, group % 4 == 0
    def fit(mask, regularization):
        xx, yy, ww = x[mask], y[mask], sw[mask]
        ww = ww/ww.sum()
        def objective(w):
            logits = xx@w
            loss = np.sum(ww*(np.logaddexp(0, logits)-yy*logits))
            gradient = xx.T@(ww*(expit(logits)-yy))
            loss += .5*regularization*np.dot(w[1:], w[1:])
            gradient[1:] += regularization*w[1:]
            return loss, gradient
        result = minimize(objective, np.zeros(8), jac=True, method="L-BFGS-B",
                          options={"maxiter": 300, "ftol": 1e-10, "gtol": 1e-7})
        if not result.success:
            raise RuntimeError(f"B2 fit failed: {result.message}")
        return result.x
    trials = []
    for regularization in (.01, .1, 1.):
        w = fit(training, regularization)
        logits = x[validation]@w
        loss = np.average(np.logaddexp(0, logits)-y[validation]*logits, weights=sw[validation])
        trials.append({"regularization": regularization, "validation_log_loss": float(loss)})
    selected = min(trials, key=lambda z: z["validation_log_loss"])["regularization"]
    coefficients = fit(np.ones(len(y), dtype=bool), selected)
    record = {"regularization_trials": trials, "selected_regularization": selected,
              "coefficients": coefficients.tolist(), "frames": len(y),
              "base_geometries": len(np.unique(group)),
              "positive_fraction": float(np.average(y, weights=sw)),
              "fitting": "8-coefficient regularized logistic regression only; no neural network training."}
    write_json(output/"b2_fit.json", record)
    np.savez_compressed(output/"replay_training.npz", features=x, labels=y, base_id=group)
    return record


def calibration_rank(item, budget):
    s = item["summary"]
    false = s["false_slow"] if s["false_slow"] is not None else 1.
    collision = s["collision"] if s["collision"] is not None else 1.
    return (false > budget+1e-12, false if false > budget+1e-12 else 0.,
            collision, s["restricted_time"], item["threshold"], item.get("width", 0.))


def calibrate(config, workers):
    write_json(ROOT/"execution_status.json", {"stage":"calibration_running","test_started":False,
                                            "planned_calibration_episodes":58080})
    selection = read_json(ROOT/"development_selection.json")
    if not selection["reviewed"]:
        raise RuntimeError("Development diagnostics must be reviewed before calibration.")
    revision, weights = selection["revision"], selection["weights"]
    output = ROOT/"calibration"/revision
    output.mkdir(parents=True, exist_ok=True)
    scenes, pars = read_json(ROOT/"scenes_calibration.json"), parameters(config)
    fit_path = output/"b2_fit.json"
    if not fit_path.exists():
        _, replays, _ = execute(tasks_for(scenes, [{"model":"B0","threshold":0.}],
                                         weights, pars, "calibration", revision, replay=True),
                               output/"nominal_replay.csv", workers)
        # The replay arrays are persisted at fitting; interrupted replay collection is
        # reconstructed only from calibration observations, never from test data.
        if len(replays) != 480:
            replays = [run_one(t) for t in tasks_for(scenes, [{"model":"B0","threshold":0.}],
                                                   weights, pars, "calibration", revision, replay=True)]
            replays = [(r, x, info) for r, _, x, info in replays]
        fit = fit_b2(replays, output)
    else:
        fit = read_json(fit_path)
    specs = [{"model":"B0", "threshold":0.}]
    for model in ("B1", "B2", "M", "A0", "A1"):
        widths = [np.pi/6, np.pi/3] if model == "B1" else [0.]
        for width in widths:
            for threshold in config["thresholds"]:
                spec = {"model":model, "threshold":threshold, "width":float(width),
                        "variant":f"width{round(np.rad2deg(width)):g}" if model == "B1" else ""}
                if model == "B2":
                    spec["coefficients"] = fit["coefficients"]
                specs.append(spec)
    rows, _, _ = execute(tasks_for(scenes, specs, weights, pars, "calibration",
                                   revision, diagnose=True),
                         output/"episodes.csv", workers)
    curves = []
    for spec in specs:
        subset = [r for r in rows if r["configuration"] == spec["model"]
                  and float(r["threshold"]) == spec["threshold"]
                  and abs(float(r["width"])-spec.get("width", 0.)) < 1e-12]
        curves.append({**spec, "summary": summary(subset, danger_only=True),
                       "all_scenarios": summary(subset)})
    chosen = {}
    for model in MODES:
        candidates = [c for c in curves if c["model"] == model]
        chosen[model] = min(candidates, key=lambda c: calibration_rank(c, config["false_slow_budget"]))
    strongest = min(("B1", "B2"), key=lambda m: calibration_rank(chosen[m], config["false_slow_budget"]))
    write_json(output/"tradeoff.json", curves)
    write_json(ROOT/"working_points.json", {"revision": revision, "weights": weights,
        "selected": chosen, "strongest_simple": strongest,
        "budget_note": "Pooled C/D nominal-safe false-slow upper bound, not exact matching."})
    print(json.dumps({"working_points": chosen, "strongest_simple": strongest}, ensure_ascii=False), flush=True)


def freeze(config):
    selected = read_json(ROOT/"working_points.json")
    if not (ROOT/"calibration"/selected["revision"]/"diagnostics.json").exists():
        raise RuntimeError("Run calibration analysis before the pretest freeze.")
    if (ROOT/"frozen").exists():
        raise RuntimeError("A frozen snapshot already exists; do not overwrite it.")
    frozen = ROOT/"frozen"; frozen.mkdir()
    for path in ROOT.glob("*.py"):
        shutil.copyfile(path, frozen/path.name)
    for name in ("config.json", "working_points.json", "development_selection.json", "protocol.md",
                 "implementation_notes.md"):
        shutil.copyfile(ROOT/name, frozen/name)
    write_json(ROOT/"pretest_freeze.json", {
        "time": datetime.now().isoformat(), "revision": selected["revision"],
        "base_geometries":420, "episodes_per_configuration":1680, "test_episodes":10080,
        "test_results_seen":False,
        "source_preservation": "Plain source/configuration copies; no digests.",
        "working_points":selected,
    })
    write_json(ROOT/"execution_status.json", {"stage":"pretest_frozen", "test_started":False})


def run_test(config, workers):
    frozen = read_json(ROOT/"pretest_freeze.json")
    for path in (ROOT/"frozen").iterdir():
        if path.suffix in (".py", ".json") and (ROOT/path.name).read_bytes() != path.read_bytes():
            raise RuntimeError(f"Changed after freeze: {path.name}")
    work = frozen["working_points"]
    count, seed = config["splits"]["test"]
    scenes_path = ROOT/"scenes_test.json"
    if not scenes_path.exists():
        write_json(scenes_path, generate_scenes(count, seed))
    write_json(ROOT/"execution_status.json", {"stage":"test_running", "test_started":True,
                                            "planned_test_episodes":10080})
    rows, _, _ = execute(tasks_for(read_json(scenes_path), list(work["selected"].values()),
                                   work["weights"], parameters(config), "test", work["revision"]),
                         ROOT/"test"/"episodes.csv", workers)
    if len(rows) != 10080:
        raise RuntimeError(f"Incomplete test: {len(rows)} / 10080")
    write_json(ROOT/"execution_status.json", {"stage":"test_complete", "test_started":True,
                                            "completed_test_episodes":len(rows)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare","develop","calibrate","freeze","test"))
    parser.add_argument("--revision", default="r0")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare()
    config = read_json(ROOT/"config.json")
    if args.stage in ("develop","calibrate") and (ROOT/"pretest_freeze.json").exists():
        raise RuntimeError("Development/calibration are closed after the pretest freeze.")
    if args.stage == "develop":
        develop(config, args.revision, args.workers)
    elif args.stage == "calibrate":
        calibrate(config, args.workers)
    elif args.stage == "freeze":
        freeze(config)
    elif args.stage == "test":
        run_test(config, args.workers)


if __name__ == "__main__":
    main()
