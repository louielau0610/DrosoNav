"""Actual five-seed training/freeze/test; old results are never read for fitting."""
import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .primitive_core import Config
from .coordination_core import TrajectoryOracle
from .replication_core import VERSION, METHODS, SEEDS, SeedPolicy, training_worlds, subset, seed_batch, repeat_worlds, primary_worlds, generalization_worlds, rollout, metrics

HERE = Path(__file__).parent


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def snapshot(out, name):
    dest = out/name
    dest.mkdir(exist_ok=False)
    (dest/"__init__.py").write_text("", encoding="utf-8")
    files = [HERE/"primitive_core.py", HERE/"coordination_core.py", HERE/"replication_protocol.md",
             HERE/"test_replication.py", *HERE.glob("replication_*.py")]
    for file in dict.fromkeys(files):
        shutil.copy2(file, dest/file.name)


def initialize(out):
    out.mkdir(parents=True, exist_ok=False)
    snapshot(out, "source")
    train, dev = training_worlds(245101), training_worlds(245201)
    torch.save(train, out/"train_worlds.pt"); torch.save(dev, out/"dev_worlds.pt")
    save(out/"protocol.json", dict(version=VERSION, seeds=SEEDS, methods=METHODS,
        train_seed=245101, dev_seed=245201, primary_seed=245301, general_seed=245401, diagnostic_seed=245501,
        train_worlds=90, dev_worlds=90, per_seed_batch=15, updates=720, maximum_updates=960,
        lr_schedule={0:.008, 240:.004, 480:.002}, dev_interval=60,
        selection="per-fit lowest normalized dev objective",
        extension="last120: any method mean best improvement >3% OR any fit >5% => all extend960",
        primary_comparisons=["roles-generic/high_slow", "roles-functional_ff/high_slow", "roles-functional_state/high_slow",
                             "functional_state-generic_state/high_slow", "roles-generic/matched_slow"],
        interval="99% for five main contrasts, seed/base-world paired bootstrap",
        test_scenarios=552, independent_test_contexts=108,
        runtime=dict(python=".".join(str(v) for v in sys.version_info[:3]),
                     torch=str(torch.__version__).split("+")[0], numpy=np.__version__.split("+")[0]),
        train_test_separate=True, synthetic_only=True))


def reach(out, updates=120):
    torch.set_num_threads(1)
    dest = out/"reachability"
    dest.mkdir(exist_ok=True)
    w = training_worlds(245001)
    selected = [j for j, (a, v, t) in enumerate(w["tasks"]) if a != 0 and v == .18 and t == 1][:4]
    w = subset(w, selected*2)
    w["motor_tau"][:] = .085
    w["available"][:] = 1.
    w["speed"][:] = .18
    w["base_ids"] = [f"feasibility_base_{j % 4}" for j in range(8)]
    w["ids"] = [f"feasibility_case_{j}" for j in range(8)]
    for j in range(4, 8):
        w["available"][130:, j, j-4] = 0.
    torch.save(w, dest/"worlds.pt")
    model = TrajectoryOracle(8); model.nseeds = 1
    optimizer = torch.optim.Adam(model.parameters(), lr=.08)
    history, best, begin = [], float("inf"), 0
    if (dest/"resume.pt").exists():
        old = torch.load(dest/"resume.pt", weights_only=False)
        model.load_state_dict(old["model"]); optimizer.load_state_dict(old["optimizer"])
        history, best, begin = old["history"], old["best"], old["step"]+1
    for step in range(begin, updates+1):
        if step:
            optimizer.zero_grad(set_to_none=True)
            rollout(model, w, backward=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
        if step % 20 == 0 or step == updates:
            with torch.no_grad():
                loss, trace = rollout(model, w, collect=True)
            frame = pd.DataFrame(metrics(trace, w, [0]))
            history.append(dict(update=step, objective=float(loss[0]), joint_pass=float(frame.joint_pass.mean())))
            if loss[0] < best:
                best = float(loss[0]); torch.save(model.state_dict(), dest/"selected.pt")
            pd.DataFrame(history).to_csv(dest/"history.csv", index=False)
            print(f"reach {step}: loss={loss[0]:.4f} pass={frame.joint_pass.mean():.3f}", flush=True)
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history, best=best, step=updates), dest/"resume.pt")
    model.load_state_dict(torch.load(dest/"selected.pt", weights_only=True))
    with torch.no_grad():
        _, trace = rollout(model, w, collect=True)
    frame = pd.DataFrame(metrics(trace, w, [0])); frame.to_csv(dest/"metrics.csv", index=False)
    np.savez_compressed(dest/"trace.npz", **trace)
    save(dest/"status.json", dict(updates=updates, all_demonstrated=bool(frame.joint_pass.all()),
                                 meaning="eight privileged feasibility samples, not a universal bound"))


def train_method(out, kind, updates):
    torch.set_num_threads(1)
    dest = out/"models"/kind
    dest.mkdir(parents=True, exist_ok=True)
    train = torch.load(out/"train_worlds.pt", weights_only=False)
    dev_base = torch.load(out/"dev_worlds.pt", weights_only=False)
    dev = repeat_worlds(dev_base, len(SEEDS))
    model = SeedPolicy(kind, SEEDS)
    optimizer = torch.optim.Adam(model.parameters(), lr=.008)
    begin, elapsed, history = 0, 0., []
    best = np.full(5, np.inf); selected = np.zeros(5, dtype=int)
    if (dest/"resume.pt").exists():
        old = torch.load(dest/"resume.pt", weights_only=False)
        model.load_state_dict(old["model"]); optimizer.load_state_dict(old["optimizer"])
        begin, elapsed, history, best, selected = [old[k] for k in ("step", "elapsed", "history", "best", "selected")]
        if begin >= updates:
            return json.loads((dest/"models.json").read_text(encoding="utf-8"))
        for file in ("resume.pt", "models.json"):
            target = dest/f"budget_{begin}_{file}"
            if (dest/file).exists() and not target.exists(): shutil.copy2(dest/file, target)
        begin += 1
    started = time.perf_counter()
    for step in range(begin, updates+1):
        learning_rate = .008 if step <= 240 else (.004 if step <= 480 else .002)
        for group in optimizer.param_groups: group["lr"] = learning_rate
        train_loss = np.full(5, np.nan)
        if step:
            optimizer.zero_grad(set_to_none=True)
            train_loss, _ = rollout(model, seed_batch(train, SEEDS, step), backward=True)
            model.clip_gradients(); optimizer.step()
        if step % 60 == 0 or step == updates:
            with torch.no_grad():
                score, trace = rollout(model, dev, collect=True)
            frame = pd.DataFrame(metrics(trace, dev, SEEDS))
            passed = frame.groupby("seed").joint_pass.mean()
            for j, seed in enumerate(SEEDS):
                fit = dest/str(seed); fit.mkdir(exist_ok=True)
                if step == 0: torch.save(model.single_weights(j), fit/"initial.pt")
                if score[j] < best[j]:
                    best[j], selected[j] = score[j], step
                    torch.save(model.single_weights(j), fit/"selected.pt")
                    frame[frame.seed == seed].to_csv(fit/"selected_dev.csv", index=False)
                if step in (240, 480, 720, 960):
                    torch.save(model.single_weights(j), fit/f"budget_{step}.pt")
                history.append(dict(kind=kind, seed=seed, update=step, train_loss=float(train_loss[j]),
                    dev_objective=float(score[j]), best_dev=float(best[j]), joint_pass=float(passed.loc[seed]),
                    lr=learning_rate, bundle_elapsed=elapsed+time.perf_counter()-started))
            pd.DataFrame(history).to_csv(dest/"history.csv", index=False)
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                elapsed=elapsed+time.perf_counter()-started, history=history, best=best, selected=selected), dest/"resume.pt")
            print(f"{kind} update={step}: dev_mean={score.mean():.4f} best={best.mean():.4f} pass={passed.mean():.3f}", flush=True)
    entries = []
    count = sum(p.numel() for p in model.parameters())//5
    for j, seed in enumerate(SEEDS):
        torch.save(model.single_weights(j), dest/str(seed)/"last.pt")
        entries.append(dict(kind=kind, seed=seed, updates=updates, selected_update=int(selected[j]),
                            dev_objective=float(best[j]), parameters=count,
                            effective_parameters=count-24 if kind == "no_local" else count))
    save(dest/"models.json", entries)
    return entries


def train_job(args):
    return train_method(*args)


def train(out, methods, updates, workers):
    jobs = [(out, kind, updates) for kind in methods]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries = [entry for bundle in pool.map(train_job, jobs) for entry in bundle]
    if methods != METHODS:
        return
    improvements = {}
    for kind in methods:
        history = pd.read_csv(out/"models"/kind/"history.csv")
        for seed in SEEDS:
            fit = history[history.seed == seed]
            old = fit[fit["update"] <= updates-120].best_dev.min()
            new = fit.best_dev.min()
            improvements[f"{kind}_{seed}"] = float((old-new)/old)
    means = {kind: float(np.mean([improvements[f"{kind}_{seed}"] for seed in SEEDS])) for kind in methods}
    moving = any(value > .03 for value in means.values()) or any(value > .05 for value in improvements.values())
    extend = moving and updates < 960
    save(out/"training_status.json", dict(updates=updates, entries=entries, improvements_last120=improvements,
         method_mean_improvement=means, extend=extend, development_plateau=not moving))
    if not extend:
        save(out/"frozen.json", dict(version=VERSION, methods=methods, seeds=SEEDS, entries=entries,
             updates=updates, development_plateau=not moving, status="frozen_before_test"))
    print(f"training {updates}: extend={extend}, method improvements={means}", flush=True)


def load_selected(out, kind):
    model = SeedPolicy(kind, SEEDS)
    states = [torch.load(out/"models"/kind/str(seed)/"selected.pt", weights_only=True) for seed in SEEDS]
    model.load_state_dict({key: torch.cat([state[key] for state in states], 0) for key in states[0]})
    return model


def confirm(out):
    torch.set_num_threads(1)
    json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    dest = out/"confirmation"; dest.mkdir(exist_ok=False)
    cases = {**primary_worlds(), **generalization_worlds()}
    rows = []
    for name, base in cases.items():
        torch.save(base, dest/f"{name}_worlds.pt")
        w = repeat_worlds(base, 5)
        for kind in METHODS:
            model = load_selected(out, kind)
            with torch.no_grad(): _, trace = rollout(model, w, collect=True)
            for row in metrics(trace, w, SEEDS):
                row.update(kind=kind, condition=name); rows.append(row)
            np.savez_compressed(dest/f"{name}_{kind}.npz", **trace)
        print(f"confirmed {name}", flush=True)
    frame = pd.DataFrame(rows); frame.to_csv(dest/"metrics.csv", index=False)
    frame.groupby(["condition", "kind"])[["joint_pass", "heading_late", "speed_late", "achieved_late", "fault_pass", "fault_speed", "work_J"]].mean().to_csv(dest/"summary.csv")
    save(dest/"counts.json", dict(episodes=len(frame), scenarios=frame.scenario_id.nunique(),
         independent_base_worlds=frame.base_id.nunique(), trained_instances=len(METHODS)*len(SEEDS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["init", "reach", "train", "confirm"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "init": initialize(args.output)
    elif args.stage == "reach": reach(args.output, args.updates or 120)
    elif args.stage == "train": train(args.output, args.methods, args.updates or 720, args.workers)
    else: confirm(args.output)


if __name__ == "__main__":
    main()
