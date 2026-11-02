"""Run reachability, objective development, frozen comparison, and honest reporting."""
import argparse
import copy
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .coordination_core import VERSION, BASE, TrajectoryOracle, build, worlds, subset, rollout, metrics

HERE = Path(__file__).parent
METHODS = ["roles", "generic", "ca", "central", "allocation"]
SEEDS = [401, 402]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def initialize(out):
    out.mkdir(parents=True, exist_ok=False)
    (out/"source").mkdir()
    (out/"source"/"__init__.py").write_text("", encoding="utf-8")
    for name in ("primitive_core.py", "coordination_core.py", "coordination_run.py", "test_coordination.py", "coordination_protocol.md"):
        shutil.copy2(HERE/name, out/"source"/name)
    save(out/"protocol.json", dict(version=VERSION, base=BASE, methods=METHODS, seeds=SEEDS,
        train_seed=224101, dev_seed=224201, oracle_seed=224001,
        test_seeds=dict(id=224301, friction=224401, servo=224501, contact=224601, combined=224701),
        train_worlds=90, dev_worlds=45, objective_candidates=["legacy", "normalized"],
        pilot_updates=60, initial_comparison_updates=240,
        extension_rule="all methods extend to 480 then 960 if any best dev improves >3% over final 60 updates",
        no_test_tuning=True))


def reach(out, updates=120):
    torch.set_num_threads(1)
    dest = out/"reachability"
    dest.mkdir(exist_ok=True)
    w = worlds(224001, oracle=True)
    torch.save(w, dest/"worlds.pt")
    model = TrajectoryOracle(len(w["ids"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=.08)
    history, best, best_step, begin, elapsed = [], float("inf"), 0, 0, 0.
    if (dest/"resume.pt").exists():
        previous = torch.load(dest/"resume.pt", weights_only=False)
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        history, best, best_step, begin, elapsed = [previous[k] for k in ("history", "best", "best_step", "step", "elapsed")]
    started = time.perf_counter()
    for step in range(begin if not history else begin+1, updates+1):
        if step:
            optimizer.zero_grad(set_to_none=True)
            score, _ = rollout(model, w, backward=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
        if step % 20 == 0 or step == updates:
            with torch.no_grad():
                score, trace = rollout(model, w, collect=True)
            frame = pd.DataFrame(metrics(trace, w))
            history.append(dict(update=step, objective=score, joint_pass=float(frame.joint_pass.mean()),
                                seconds=elapsed+time.perf_counter()-started))
            if score < best:
                best, best_step = score, step
                torch.save(model.state_dict(), dest/"selected.pt")
            pd.DataFrame(history).to_csv(dest/"history.csv", index=False)
            print(f"oracle {step}: objective={score:.4f} late_joint={frame.joint_pass.mean():.3f}", flush=True)
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history,
        best=best, best_step=best_step, step=updates, elapsed=elapsed+time.perf_counter()-started), dest/"resume.pt")
    model.load_state_dict(torch.load(dest/"selected.pt", weights_only=True))
    with torch.no_grad():
        _, trace = rollout(model, w, collect=True)
    frame = pd.DataFrame(metrics(trace, w))
    frame.to_csv(dest/"metrics.csv", index=False)
    np.savez_compressed(dest/"selected_trace.npz", **trace)
    passed = bool(frame.joint_pass.all())
    save(dest/"status.json", dict(selected_update=best_step, attempted_updates=updates,
        all_targets_demonstrated=passed, joint_pass=float(frame.joint_pass.mean()),
        meaning="constructive privileged feasibility evidence only; failure does not prove unreachability"))
    return passed


def evaluate(model, w, objective):
    with torch.no_grad():
        score, trace = rollout(model, w, objective, collect=True)
        normalized = score if objective == "normalized" else rollout(model, w, "normalized")[0]
    frame = pd.DataFrame(metrics(trace, w))
    return normalized, float(frame.joint_pass.mean()), frame


def fit(out, name, kind, seed, objective, updates, train, dev, resume=False):
    dest = out/name
    dest.mkdir(exist_ok=resume)
    model = build(kind, seed)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.008)
    history, best, best_step, begin = [], float("inf"), 0, 0
    elapsed = 0.
    if resume:
        previous = torch.load(dest/"resume.pt", weights_only=False)
        for file in ("resume.pt", "selected.pt", "model.json"):
            archived = dest/f"budget_{previous['step']}_{file}"
            if not archived.exists():
                shutil.copy2(dest/file, archived)
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        history, best, best_step, begin, elapsed = [previous[k] for k in ("history", "best", "best_step", "step", "elapsed")]
    started = time.perf_counter()
    for step in range(begin if not resume else begin+1, updates+1):
        train_score = None
        if step:
            rng = np.random.default_rng(441000+step)
            batch = subset(train, rng.choice(len(train["ids"]), 15, replace=False).tolist())
            optimizer.zero_grad(set_to_none=True)
            train_score, _ = rollout(model, batch, objective, backward=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        if step % 20 == 0 or step == updates:
            score, passed, frame = evaluate(model, dev, objective)
            if step == 0:
                torch.save(model.state_dict(), dest/"initial.pt")
            if score < best:
                best, best_step = score, step
                torch.save(model.state_dict(), dest/"selected.pt")
                frame.to_csv(dest/"selected_dev.csv", index=False)
            history.append(dict(update=step, train_objective=train_score, normalized_dev=score,
                joint_pass=passed, seconds=elapsed+time.perf_counter()-started))
            pd.DataFrame(history).to_csv(dest/"history.csv", index=False)
            print(f"{name} {step}: norm_dev={score:.4f} joint={passed:.3f} best={best_step}", flush=True)
    elapsed += time.perf_counter()-started
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history,
        best=best, best_step=best_step, step=updates, elapsed=elapsed), dest/"resume.pt")
    entry = dict(name=name, kind=kind, seed=seed, objective=objective, updates=updates,
                 selected_update=best_step, normalized_dev=best, seconds=elapsed,
                 parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 executed_optimizer_updates=updates)
    save(dest/"model.json", entry)
    return entry


def fit_job(args):
    torch.set_num_threads(1)
    return fit(*args)


def snapshot(out, name):
    dest = out/name
    dest.mkdir(exist_ok=False)
    (dest/"__init__.py").write_text("", encoding="utf-8")
    for file in ("primitive_core.py", "coordination_core.py", "coordination_run.py", "coordination_analysis.py", "test_coordination.py", "coordination_protocol.md"):
        shutil.copy2(HERE/file, dest/file)


def pilot(out):
    torch.set_num_threads(1)
    dest = out/"objective_development"
    dest.mkdir(exist_ok=False)
    train, dev = worlds(224101, 2), worlds(224201)
    torch.save(train, out/"train_worlds.pt")
    torch.save(dev, out/"dev_worlds.pt")
    snapshot(out, "development_source")
    jobs = [(dest, f"{kind}_{objective}", kind, 400, objective, 60, train, dev)
            for objective in ("legacy", "normalized") for kind in ("roles", "ca")]
    with ProcessPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(fit_job, jobs))
    means = {mode: float(np.mean([e["normalized_dev"] for e in entries if e["objective"] == mode]))
             for mode in ("legacy", "normalized")}
    choice = min(means, key=means.get)
    save(out/"objective_frozen.json", dict(objective=choice, development_means=means,
        entries=entries, selected_before_comparison=True, test_opened=False))
    print(f"FROZEN common objective={choice}; scores={means}", flush=True)


def train(out, updates=240):
    torch.set_num_threads(1)
    objective = json.loads((out/"objective_frozen.json").read_text(encoding="utf-8"))["objective"]
    train_worlds = torch.load(out/"train_worlds.pt", weights_only=False)
    dev = torch.load(out/"dev_worlds.pt", weights_only=False)
    dest = out/"comparison"
    dest.mkdir(exist_ok=True)
    if not (out/"comparison_source").exists():
        snapshot(out, "comparison_source")
    elif not (out/f"continuation_{updates}_source").exists():
        snapshot(out, f"continuation_{updates}_source")
    jobs = [(dest, f"{kind}_{seed}", kind, seed, objective, updates, train_worlds, dev,
             (dest/f"{kind}_{seed}"/"resume.pt").exists()) for kind in METHODS for seed in SEEDS
            if not (updates > 240 and kind == "allocation")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        entries = list(pool.map(fit_job, jobs))
    if updates > 240:
        entries.extend(json.loads((dest/f"allocation_{seed}"/"model.json").read_text(encoding="utf-8")) for seed in SEEDS)
    improvements = {}
    for entry in entries:
        if entry["kind"] == "allocation":
            improvements[entry["name"]] = None  # restricted reference; not a converged-baseline claim
            continue
        history = pd.read_csv(dest/entry["name"]/"history.csv")
        old = history[history["update"] <= updates-60].normalized_dev.min()
        improvements[entry["name"]] = float((old-entry["normalized_dev"])/old)
    moving = any(value > .03 for value in improvements.values() if value is not None)
    extend = moving and updates < 960
    save(out/"training_status.json", dict(updates=updates, entries=entries,
        improvements_last60=improvements, extend_all=extend,
        budget_sufficient_for_plateau=not moving, plateau_scope="neural networks only; allocation capped at 240"))
    if not extend:
        save(out/"comparison_frozen.json", dict(entries=entries, objective=objective,
             status="frozen_before_independent_test", plateau=not moving))
    print(f"TRAINING budget={updates}; extend_all={extend}; improvements={improvements}", flush=True)


def confirm(out):
    torch.set_num_threads(1)
    frozen = json.loads((out/"comparison_frozen.json").read_text(encoding="utf-8"))
    protocol = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    dest = out/"confirmation"
    dest.mkdir(exist_ok=False)
    rows = []
    for shift, seed in protocol["test_seeds"].items():
        w = worlds(seed)
        if shift != "id":
            w = worlds(seed, shift=shift)
        torch.save(w, dest/f"{shift}_worlds.pt")
        for entry in frozen["entries"]:
            model = build(entry["kind"], entry["seed"])
            model.load_state_dict(torch.load(out/"comparison"/entry["name"]/"selected.pt", weights_only=True))
            with torch.no_grad():
                _, trace = rollout(model, w, frozen["objective"], collect=True)
            for row in metrics(trace, w):
                row.update(kind=entry["kind"], seed=entry["seed"], shift=shift)
                rows.append(row)
            np.savez_compressed(dest/f"{shift}_{entry['name']}.npz", **trace)
        print(f"confirmed {shift}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(dest/"metrics.csv", index=False)
    frame.groupby(["shift", "kind"]).mean(numeric_only=True).to_csv(dest/"summary.csv")
    save(dest/"counts.json", dict(episodes=len(frame), independent_worlds=frame.scenario_id.nunique()))
    print(frame.groupby(["shift", "kind"])[["joint_pass", "heading_late", "speed_late"]].mean().to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["init", "reach", "pilot", "train", "confirm"])
    p.add_argument("output", type=Path)
    p.add_argument("--updates", type=int)
    args = p.parse_args()
    if args.stage == "init":
        initialize(args.output)
    elif args.stage == "reach":
        reach(args.output, args.updates or 120)
    elif args.stage == "pilot":
        pilot(args.output)
    elif args.stage == "train":
        train(args.output, args.updates or 240)
    else:
        confirm(args.output)


if __name__ == "__main__":
    main()
