"""Fixed-budget stability experiments, new data, independent confirmation after freeze."""
import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .replication_core import seed_batch, repeat_worlds, metrics
from .stability_core import VERSION, SEEDS, InterfacePolicy, pool, nested_large, test_worlds, rollout

HERE = Path(__file__).parent
EXPERIMENTS = {
    "nominal_roles": ("roles", False, 50, 2),
    "nominal_long": ("roles", False, 150, 2),
    "covered_roles": ("roles", True, 50, 2),
    "covered_long": ("roles", True, 150, 2),
    "covered_generic": ("generic", True, 50, 2),
    "covered_functional_state": ("functional_state", True, 50, 2),
    "covered_generic_state": ("generic_state", True, 50, 2),
    "covered_functional_memory": ("functional_memory", True, 50, 2),
    "covered_generic_memory": ("generic_memory", True, 50, 2),
    "covered_ca": ("ca", True, 50, 2),
    "covered_no_local": ("no_local", True, 50, 2),
    "large_functional_state": ("functional_state", True, 50, 8),
    "large_generic_state": ("generic_state", True, 50, 8),
}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def snapshot(dest):
    dest.mkdir(exist_ok=False)
    (dest/"__init__.py").write_text("", encoding="utf-8")
    for name in ("stability_core.py", "stability_run.py", "stability_analysis.py", "stability_feasibility.py", "stability_fault_readout.py", "stability_protocol.md",
                 "test_stability.py", "primitive_core.py", "replication_core.py", "coordination_core.py"):
        source = HERE/name
        if source.exists():
            shutil.copy2(source, dest/name)


def initialize(out, legs=6):
    out.mkdir(parents=True, exist_ok=False)
    snapshot(out/"source")
    offset = 0 if legs == 6 else 1000
    entries = EXPERIMENTS if legs == 6 else {f"covered_{k}": (k, True, 50, 2) for k in ("roles", "ca", "functional_state", "generic_state")}
    save(out/"protocol.json", dict(version=VERSION, seeds=SEEDS, legs=legs,
        experiments=entries, updates=960 if legs == 6 else 360, batch=15,
        train_seed=346101+offset, dev_seed=346201+offset, test_seed=346301+offset,
        unseen_seed=346401+offset, diagnostic_seed=346501+offset,
        independent_bases=48, budgets=[120, 360, 720, 960] if legs == 6 else [120, 360],
        selection="per-seed minimum mixed-development objective within each budget",
        synthetic=True, test_not_generated=True))
    for covered, repeats, name in [(False, 2, "nominal"), (True, 2, "covered"), (True, 8, "large")]:
        w = pool(346101+offset, repeats, covered, legs)
        if name == "large":
            w = nested_large(torch.load(out/"train_covered.pt", weights_only=False), w)
        torch.save(w, out/f"train_{name}.pt")
    torch.save(pool(346201+offset, 2, True, legs, development=True), out/"dev_worlds.pt")


def train_one(args):
    out, name, updates = args
    torch.set_num_threads(1)
    protocol = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    kind, covered, chunk, repeats = protocol["experiments"][name]
    train = torch.load(out/f"train_{'large' if repeats == 8 else ('covered' if covered else 'nominal')}.pt", weights_only=False)
    dev = repeat_worlds(torch.load(out/"dev_worlds.pt", weights_only=False), len(SEEDS))
    model = InterfacePolicy(kind, SEEDS, protocol["legs"])
    optimizer = torch.optim.Adam(model.parameters(), lr=.008)
    dest = out/"models"/name
    dest.mkdir(parents=True, exist_ok=True)
    begin, elapsed, history = 0, 0., []
    best, selected = np.full(len(SEEDS), np.inf), np.zeros(len(SEEDS), dtype=int)
    if (dest/"resume.pt").exists():
        old = torch.load(dest/"resume.pt", weights_only=False)
        model.load_state_dict(old["model"]); optimizer.load_state_dict(old["optimizer"])
        begin, elapsed, history, best, selected = [old[k] for k in ("step", "elapsed", "history", "best", "selected")]
        if begin >= updates:
            return
        begin += 1
    started = time.perf_counter()
    for step in range(begin, updates+1):
        lr = .008 if step <= 240 else (.004 if step <= 480 else .002)
        for group in optimizer.param_groups:
            group["lr"] = lr
        train_loss = np.full(len(SEEDS), np.nan)
        gradient = np.full(len(SEEDS), np.nan)
        if step:
            optimizer.zero_grad(set_to_none=True)
            train_loss, _ = rollout(model, seed_batch(train, SEEDS, step), backward=True, chunk=chunk)
            gradient = torch.sqrt(sum(p.grad.flatten(1).square().sum(1) for p in model.parameters())).numpy()
            model.clip_gradients(); optimizer.step()
        if step % 60 == 0 or step == updates:
            with torch.no_grad():
                score, trace = rollout(model, dev, collect=True)
            frame = pd.DataFrame(metrics(trace, dev, SEEDS))
            means = frame.groupby("seed")[["joint_pass", "speed_late", "heading_late", "fault_speed"]].mean()
            for j, seed in enumerate(SEEDS):
                fit = dest/str(seed); fit.mkdir(exist_ok=True)
                if step == 0:
                    torch.save(model.single_weights(j), fit/"initial.pt")
                if score[j] < best[j]:
                    best[j], selected[j] = score[j], step
                    torch.save(model.single_weights(j), fit/"selected.pt")
                    frame[frame.seed == seed].to_csv(fit/"selected_dev.csv", index=False)
                if step in (120, 360, 720, 960):
                    torch.save(model.single_weights(j), fit/f"last_{step}.pt")
                    shutil.copy2(fit/"selected.pt", fit/f"budget_{step}.pt")
                    shutil.copy2(fit/"selected_dev.csv", fit/f"budget_{step}_dev.csv")
                history.append(dict(experiment=name, seed=seed, update=step, train_loss=float(train_loss[j]),
                    gradient_norm=float(gradient[j]), dev_objective=float(score[j]), best_dev=float(best[j]),
                    selected_update=int(selected[j]), lr=lr, elapsed=elapsed+time.perf_counter()-started,
                    **{key: float(value) for key, value in means.loc[seed].items()}))
            pd.DataFrame(history).to_csv(dest/"history.csv", index=False)
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                elapsed=elapsed+time.perf_counter()-started, history=history, best=best, selected=selected), dest/"resume.pt")
            print(f"{name} {step}: loss={score.mean():.4f} speed={means.speed_late.mean():.4f} pass={means.joint_pass.mean():.3f}", flush=True)
    save(dest/"status.json", dict(updates=updates, selected=selected.tolist(), best=best.tolist(),
        parameters=sum(p.numel() for p in model.parameters())//len(SEEDS)))


def train(out, names, updates, workers):
    with ProcessPoolExecutor(max_workers=workers) as executor:
        list(executor.map(train_one, [(out, name, updates) for name in names]))


def load_model(out, name, budget=None):
    protocol = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    kind = protocol["experiments"][name][0]
    model = InterfacePolicy(kind, SEEDS, protocol["legs"])
    file = "selected.pt" if budget is None else f"budget_{budget}.pt"
    states = [torch.load(out/"models"/name/str(seed)/file, weights_only=True) for seed in SEEDS]
    model.load_state_dict({key: torch.cat([state[key] for state in states], 0) for key in states[0]})
    return model


def freeze(out):
    protocol = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    statuses = {name: json.loads((out/"models"/name/"status.json").read_text(encoding="utf-8")) for name in protocol["experiments"]}
    if any(s["updates"] != protocol["updates"] for s in statuses.values()):
        raise ValueError("Finish the specified training budgets before freezing")
    snapshot(out/"frozen_source")
    save(out/"frozen.json", dict(protocol=protocol, statuses=statuses, test_not_generated=True))


def confirm(out):
    torch.set_num_threads(1)
    frozen = json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    p = frozen["protocol"]
    dest = out/"confirmation"; dest.mkdir(exist_ok=False)
    cases = {**test_worlds(p["test_seed"], p["legs"]), **test_worlds(p["unseen_seed"], p["legs"], unseen=True)}
    rows = []
    for condition, base in cases.items():
        torch.save(base, dest/f"{condition}_worlds.pt")
        w = repeat_worlds(base, len(SEEDS))
        for name in p["experiments"]:
            for budget in p["budgets"]:
                model = load_model(out, name, budget)
                with torch.no_grad():
                    _, trace = rollout(model, w, collect=True)
                for j, row in enumerate(metrics(trace, w, SEEDS)):
                    row.update(experiment=name, condition=condition, budget=budget)
                    row["command_range"] = float(np.ptp(trace["action"][225:, j], axis=0).mean())
                    row["realized_range"] = float(np.ptp(trace["q"][225:, j], axis=0).mean())
                    rows.append(row)
                if budget == p["updates"]:
                    np.savez_compressed(dest/f"{condition}_{name}.npz", **trace)
        pd.DataFrame(rows).to_csv(dest/"metrics.csv", index=False)
        print(f"confirmed {condition}", flush=True)
    save(dest/"counts.json", dict(episodes=len(rows), scenarios=48*len(cases), independent_bases=96,
         trained_fits=len(p["experiments"])*len(SEEDS), budgets=p["budgets"], opened_once=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("init", "train", "freeze", "confirm"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--legs", type=int, choices=(4, 6), default=6)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "init": initialize(args.output, args.legs)
    elif args.stage == "freeze": freeze(args.output)
    elif args.stage == "confirm": confirm(args.output)
    else:
        p = json.loads((args.output/"protocol.json").read_text(encoding="utf-8"))
        train(args.output, args.methods or list(p["experiments"]), args.updates or p["updates"], args.workers)


if __name__ == "__main__":
    main()
