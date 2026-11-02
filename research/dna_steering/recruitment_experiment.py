"""Prepared execution harness. No experiments are run on import.

Commands: develop OUTPUT; confirm OUTPUT; report OUTPUT.
This module is handed to the user's execution agent; authoring did not train it.
"""
import argparse
import json
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import differential_evolution
from .envs import Config, HeadingPlant, wrap
from .evaluate import rollout_policy, objective_v2, metrics
from .recruitment_models import VERSION, KINDS, ABLATIONS, bounds, initial, expand, policy
from .recruitment_worlds import worlds, repeat_worlds, SPLITS, CONDITIONS

HERE = Path(__file__).parent
SEEDS = [11011, 11012, 11013]
POPULATION, GENERATIONS = 48, 24


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class PopulationObjective:
    """Streaming version of existing objective_v2, sharing the actual plant class."""
    def __init__(self, kind, w, config):
        self.kind, self.w, self.c = kind, w, config
        self.history = []

    def __call__(self, candidates):
        a = np.asarray(candidates)
        scalar = a.ndim == 1
        a = a[:, None] if scalar else a
        count, n, length = a.shape[1], len(self.w["ids"]), len(self.w["t"])
        w = repeat_worlds(self.w, count)
        plant = HeadingPlant(w, self.c)
        p = np.repeat(expand(self.kind, a), n, axis=1)
        controller = policy(self.kind, p, n*count, self.c)
        total = np.zeros(count)
        is_step = w["family"] == "step"
        for i in range(length):
            error = wrap(w["target"][i]-plant.theta)
            raw = controller.act(plant.observe(i))
            previous = plant.command.copy()
            plant.step(raw, i)
            u = plant.command
            per_world = (np.abs(error)+.01*u*u+.1*np.maximum(0., -np.sign(w["amplitude"])*error)*is_step)/length
            if i:
                per_world += .001*((u-previous)/self.c.dt)**2/(length-1)
            total += per_world.reshape(count, n).mean(axis=1)
        for parameters, score in zip(a.T, total):
            self.history.append(dict(evaluation=len(self.history)+1, objective=float(score),
                                     active_parameters=parameters.tolist()))
        return float(total[0]) if scalar else total


class Recorder:
    def __init__(self, controller):
        self.controller = controller
        self.extra = {k: [] for k in ("recruit_right", "recruit_left", "urgency_or_gate")}

    def __getattr__(self, key):
        return getattr(self.controller, key)

    def act(self, obs):
        action = self.controller.act(obs)
        for key, attribute in zip(self.extra, ("right", "left", "gate")):
            value = getattr(self.controller, attribute, np.zeros(len(obs)))
            self.extra[key].append(np.asarray(value).copy())
        return action


def evaluate(entry, w, c):
    p = Recorder(policy(entry["kind"], entry["parameters"], len(w["ids"]), c))
    trace = rollout_policy(p, w, c)
    trace.update({key: np.array(value) for key, value in p.extra.items()})
    rows = metrics(trace, w, c, entry["name"])
    for j, row in enumerate(rows):
        row.update(kind=entry["kind"], seed=entry["seed"], condition=str(w["condition"][j]))
        start = int(np.searchsorted(w["t"], w["event_end"][j]))
        row["post_event_MAE"] = float(np.mean(np.abs(trace["error"][start:, j])))
        row["restricted_recovery_s"] = (min(c.duration-w["event_end"][j], row["settle_or_recovery_s"])
            if row["settle_or_recovery_s"] is not None else c.duration-w["event_end"][j]) if row["family"] != "tracking" else None
    return rows, trace, objective_v2(trace, w, c)


def develop(out):
    out.mkdir(parents=True, exist_ok=False)
    source = out/"source"
    source.mkdir()
    (source/"__init__.py").write_text("", encoding="utf-8")
    for f in HERE.glob("recruitment_*.py"):
        shutil.copy2(f, source/f.name)
    for name in ("envs.py", "controllers.py", "evaluate.py", "test_recruitment.py",
                 "recruitment_design.md", "recruitment_handoff.md"):
        shutil.copy2(HERE/name, source/name)
    c = Config()
    protocol = dict(version=VERSION, status="development", splits=SPLITS, seeds=SEEDS,
                    population=POPULATION, generations=GENERATIONS,
                    evaluations_per_seed=POPULATION*(GENERATIONS+1), kinds=KINDS,
                    selection="one train champion per seed; development chooses deployable seed and artificial reference",
                    primary="seed-mean paired world nIAE; test_id and test_ood separately",
                    numpy=np.__version__, scipy=scipy.__version__)
    save(out/"protocol.json", protocol)
    train, dev = worlds("train", c), worlds("dev", c)
    np.savez_compressed(out/"train_worlds.npz", **train)
    np.savez_compressed(out/"dev_worlds.npz", **dev)
    entries, dev_rows = [], []
    for kind in KINDS:
        for seed in SEEDS:
            start = time.perf_counter()
            objective = PopulationObjective(kind, train, c)
            limits = np.asarray(bounds(kind))
            rng = np.random.default_rng(seed)
            population = rng.uniform(limits[:, 0], limits[:, 1], (POPULATION, len(limits)))
            population[0] = initial(kind)
            # Nested artificial model and retuned ablations retain a projected
            # trained candidate, charged inside the same 48-member population.
            if kind == "generic" or kind in ABLATIONS:
                full = next(e for e in entries if e["kind"] == "recruitment" and e["seed"] == seed)
                fixed = ABLATIONS.get(kind, {})
                population[1] = [v for i, v in enumerate(full["parameters"]) if i not in fixed]
            elif kind in ("fixed_residual", "scheduled", "recruitment"):
                pid = next(e for e in entries if e["kind"] == "pid" and e["seed"] == seed)
                population[1] = population[0]
                population[1, :5] = pid["parameters"]
                population[1, 5] = 0.
                if kind == "scheduled":
                    population[1, 6] = 0.
            result = differential_evolution(objective, limits, init=population, maxiter=GENERATIONS,
                polish=False, vectorized=True, updating="deferred", seed=seed, tol=0., atol=0.)
            entry = dict(name=f"{kind}_{seed}", kind=kind, seed=seed,
                         parameters=expand(kind, result.x).tolist(), train_objective=float(result.fun),
                         evaluations=len(objective.history), seconds=time.perf_counter()-start)
            rows, _, score = evaluate(entry, dev, c)
            entry.update(dev_objective=float(score), dev_failures=sum(r["failure"] for r in rows))
            entries.append(entry)
            dev_rows.extend(rows)
            save(out/f"search_{kind}_{seed}.json", objective.history)
            save(out/"models.json", entries)
            print(f"developed {entry['name']}: {entry['evaluations']} evaluations", flush=True)
    pd.DataFrame(dev_rows).to_csv(out/"dev_metrics.csv", index=False)
    selected = {kind: min((x for x in entries if x["kind"] == kind),
                          key=lambda x: (x["dev_failures"], x["dev_objective"]))["name"] for kind in KINDS}
    artificial = ["pid", "dual", "fixed_residual", "scheduled", "adrc", "generic"]
    # Select by seed-mean development objective, never by final test scores.
    best_artificial = min(artificial, key=lambda k: np.mean([e["dev_objective"] for e in entries if e["kind"] == k]))
    save(out/"frozen.json", dict(version=VERSION, models=entries, selected=selected,
        best_artificial=best_artificial, config=dev["config"],
        status="frozen_before_test", test_splits=["test_id", "test_ood"]))


def confirm(out):
    frozen = json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    dest = out/"confirmation"
    dest.mkdir(exist_ok=False)
    c = Config(**frozen["config"])
    entries = list(frozen["models"])
    for full in [e for e in entries if e["kind"] == "recruitment"]:
        for variant in [*ABLATIONS, "algebraic"]:
            p = np.array(full["parameters"])
            for index, value in ABLATIONS.get(variant, {}).items():
                p[index] = value
            entries.append(dict(name=f"direct_{variant}_{full['seed']}", kind=variant,
                                seed=full["seed"], parameters=p.tolist()))
    save(dest/"evaluated_models.json", entries)
    rows = []
    for split in frozen["test_splits"]:
        w = worlds(split, c)
        np.savez_compressed(dest/f"{split}_worlds.npz", **w)
        for entry in entries:
            new, trace, _ = evaluate(entry, w, c)
            for row in new:
                row["split"] = split
            rows.extend(new)
            np.savez_compressed(dest/f"{split}_{entry['name']}.npz", **trace)
        print(f"evaluated {split}", flush=True)
    pd.DataFrame(rows).to_csv(dest/"metrics.csv", index=False)
    report(out)


def report(out):
    """World bootstrap conditions on the three fitted seeds; not seed-population inference."""
    dest = out/"confirmation"
    frame = pd.read_csv(dest/"metrics.csv")
    frozen = json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    frame["group"] = frame.controller.str.replace(r"_\d+$", "", regex=True)
    summary = frame.groupby(["split", "group", "condition"], sort=False).agg(
        nIAE_rad=("nIAE_rad", "mean"), failure_rate=("failure", "mean"),
        action_RMS=("action_RMS", "mean"), action_TV=("action_TV", "mean")).reset_index()
    summary.to_csv(dest/"summary.csv", index=False)
    paired = []
    comparators = [frozen["best_artificial"], "bio", *ABLATIONS,
                   *[f"direct_{k}" for k in ABLATIONS], "direct_algebraic"]
    for split, part in frame.groupby("split"):
        means = part.groupby(["group", "scenario_id", "condition"])[["nIAE_rad", "failure"]].mean()
        reference = means.loc["recruitment"]
        for comparator in comparators:
            other = means.loc[comparator].reindex(reference.index)
            for metric in ("nIAE_rad", "failure"):
                delta = (reference[metric]-other[metric]).to_numpy()
                labels = reference.index.get_level_values("condition").to_numpy()
                rng = np.random.default_rng(110501)
                draws = np.zeros(5000)
                for condition in CONDITIONS:
                    d = delta[labels == condition]
                    draws += rng.choice(d, (5000, len(d)), replace=True).sum(axis=1)/len(delta)
                lo, hi = np.quantile(draws, [.025, .975])
                paired.append(dict(split=split, reference=comparator, metric=metric,
                    delta_recruitment_minus_reference=float(delta.mean()), ci95_low=float(lo), ci95_high=float(hi),
                    worlds=len(delta), inference="descriptive, conditional on fitted seeds"))
    pd.DataFrame(paired).to_csv(dest/"paired_descriptive.csv", index=False)
    save(dest/"execution_counts.json", dict(episodes=len(frame),
        independent_worlds=int(frame.scenario_id.nunique()), fitted_instances=len(frozen["models"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["develop", "confirm", "report"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"develop": develop, "confirm": confirm, "report": report}[args.stage](args.output)


if __name__ == "__main__":
    main()
