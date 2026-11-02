"""Actual pilot training, freeze, and separate one-shot test for primitive v2."""
import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .primitive_core import VERSION, Config, FAMILIES, build, make_worlds, select_worlds, rollout

HERE = Path(__file__).parent
METHODS = ["roles_only", "generic_roles", "no_filter"]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def metrics(trace, w, name, kind, seed, c):
    rows = []
    for j, sid in enumerate(w["ids"]):
        e, v = trace["error"][:, j], trace["speed_error"][:, j]
        body = trace["body"][:, j]
        # Pilot engineering threshold; not hardware safety certification.
        heading = float(np.mean(np.abs(e)))
        speed = float(np.mean(np.abs(v)))
        rows.append(dict(controller=name, kind=kind, seed=seed, scenario_id=sid,
            family=w["family"][j], heading_MAE=heading, speed_MAE=speed,
            lateral_RMS=float(np.sqrt(np.mean(body[:, 4]**2))),
            servo_work_J=float(trace["servo_work"][:, j].sum()*c.dt),
            slip_work_J=float(trace["slip_power"][:, j].sum()*c.dt),
            joint_travel_m=float(np.abs(np.diff(trace["q"][:, j], axis=0)).sum()),
            progress_m=float(np.sum(body[:, 3]*np.cos(e))*c.dt),
            failure=bool(heading > .45 or speed > .09 or np.max(np.abs(body[:, 5])) > 4.),
            short_activity=float(trace["activity"][:, j, :, 0].mean()),
            extend_activity=float(trace["activity"][:, j, :, 1].mean())))
    return rows


def develop(out, methods, seeds, updates, seed_offset=0):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    (out/"source").mkdir()
    (out/"source"/"__init__.py").write_text("", encoding="utf-8")
    for f in HERE.glob("primitive_*.py"):
        shutil.copy2(f, out/"source"/f.name)
    shutil.copy2(HERE/"test_primitives.py", out/"source"/"test_primitives.py")
    c = Config()
    train_seed, dev_seed, id_seed, ood_seed = [x+seed_offset for x in (221101, 221201, 221301, 221401)]
    train, dev = make_worlds(train_seed, 6, config=c), make_worlds(dev_seed, 4, config=c)
    protocol = dict(version=VERSION, status="development", config=asdict(c), methods=methods,
        seeds=seeds, updates=updates, batch=12, train_worlds=24, dev_worlds=16,
        train_seed=train_seed, dev_seed=dev_seed, test_id_seed=id_seed, test_ood_seed=ood_seed,
        test_per_family=8, optimizer="Adam", learning_rate=.008, gradient_clip=2.,
        chunk=50, selection="lowest dev objective among initial and every 20 updates plus final",
        note="synthetic reduced planar mechanics, preliminary study", torch=torch.__version__)
    save(out/"protocol.json", protocol)
    torch.save(train, out/"train_worlds.pt")
    torch.save(dev, out/"dev_worlds.pt")
    model_entries, histories, dev_rows = [], [], []
    for kind in methods:
        for seed in seeds:
            model = build(kind, seed, c)
            optimizer = torch.optim.Adam(model.parameters(), lr=.008)
            name = f"{kind}_{seed}"
            best_score, best_step = float("inf"), 0
            started = time.perf_counter()
            for step in range(updates+1):
                train_score = None
                if step:
                    rng = np.random.default_rng(331000+step)
                    batch = select_worlds(train, rng.choice(24, 12, replace=False).tolist())
                    optimizer.zero_grad(set_to_none=True)
                    train_score, _ = rollout(model, batch, c, backward=True, chunk=50)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                    optimizer.step()
                dev_score = None
                if step % 20 == 0 or step == updates:
                    with torch.no_grad():
                        dev_score, trace = rollout(model, dev, c, collect=True)
                    rows = metrics(trace, dev, name, kind, seed, c)
                    for row in rows:
                        row["update"] = step
                    dev_rows.extend(rows)
                    if step == 0:
                        torch.save(model.state_dict(), out/f"{name}_initial.pt")
                    if dev_score < best_score:
                        best_score, best_step = dev_score, step
                        torch.save(model.state_dict(), out/f"{name}_selected.pt")
                    print(f"{name} update={step} dev={dev_score:.5f} best={best_step}", flush=True)
                histories.append(dict(controller=name, step=step, train_objective=train_score,
                                      dev_objective=dev_score, elapsed_s=time.perf_counter()-started))
            torch.save(model.state_dict(), out/f"{name}_last.pt")
            model_entries.append(dict(name=name, kind=kind, seed=seed, selected_update=best_step,
                dev_objective=best_score, parameters=sum(p.numel() for p in model.parameters()),
                updates=updates, seconds=time.perf_counter()-started))
            save(out/"models.json", model_entries)
            pd.DataFrame(histories).to_csv(out/"training.csv", index=False)
            pd.DataFrame(dev_rows).to_csv(out/"dev_metrics.csv", index=False)
    save(out/"frozen.json", dict(version=VERSION, models=model_entries, config=asdict(c),
         test_id_seed=id_seed, test_ood_seed=ood_seed, test_per_family=8,
         status="frozen_before_test", primary="joint heading/speed tracking plus work; all methods retained"))


def confirm(out):
    torch.set_num_threads(1)
    frozen = json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    dest = out/"confirmation"
    dest.mkdir(exist_ok=False)
    c = Config(**frozen["config"])
    rows, scores = [], []
    for split in ("id", "ood"):
        w = make_worlds(frozen[f"test_{split}_seed"], frozen["test_per_family"], split == "ood", c)
        torch.save(w, dest/f"{split}_worlds.pt")
        for entry in frozen["models"]:
            model = build(entry["kind"], entry["seed"], c)
            model.load_state_dict(torch.load(out/f"{entry['name']}_selected.pt", weights_only=True))
            interventions = ([None, "no_short", "no_extend", "zero_neural"] if entry["kind"] == "recruit" else
                             [None, "no_short", "no_extend", "neutral_primitives"] if entry["kind"] == "roles_only" else [None])
            for intervention in interventions:
                model.intervention = intervention
                label = entry["kind"] if intervention is None else "direct_"+intervention
                name = f"{label}_{entry['seed']}"
                with torch.no_grad():
                    objective, trace = rollout(model, w, c, collect=True)
                new_rows = metrics(trace, w, name, label, entry["seed"], c)
                for row in new_rows:
                    row["split"] = split
                rows.extend(new_rows)
                scores.append(dict(split=split, controller=name, kind=label, objective=objective))
                np.savez_compressed(dest/f"{split}_{name}.npz", **trace)
        print(f"confirmed {split}", flush=True)
    pd.DataFrame(rows).to_csv(dest/"metrics.csv", index=False)
    pd.DataFrame(scores).to_csv(dest/"objectives.csv", index=False)
    report(out)


def report(out):
    dest = out/"confirmation"
    df = pd.read_csv(dest/"metrics.csv")
    columns = ["heading_MAE", "speed_MAE", "servo_work_J", "slip_work_J", "progress_m", "failure"]
    summary = df.groupby(["split", "kind"])[columns].mean().reset_index()
    summary.to_csv(dest/"summary.csv", index=False)
    df.groupby(["split", "kind", "family"])[columns].mean().to_csv(dest/"by_family.csv")
    df.groupby(["split", "kind", "seed"])[columns].mean().to_csv(dest/"by_seed.csv")
    comparisons = []
    for split, part in df.groupby("split"):
        means = part.groupby(["kind", "scenario_id", "family"])[columns].mean()
        candidate = "recruit" if "recruit" in part.kind.unique() else "roles_only"
        reference = means.loc[candidate]
        for kind in part.kind.unique():
            if kind == candidate:
                continue
            other = means.loc[kind].reindex(reference.index)
            labels = reference.index.get_level_values("family").to_numpy()
            for metric in ("heading_MAE", "speed_MAE", "servo_work_J", "failure"):
                delta = (reference[metric]-other[metric]).to_numpy()
                rng = np.random.default_rng(221501)
                draws = np.zeros(3000)
                for family in FAMILIES:
                    values = delta[labels == family]
                    draws += rng.choice(values, (3000, len(values)), replace=True).sum(1)/len(delta)
                lo, hi = np.quantile(draws, [.025, .975])
                comparisons.append(dict(split=split, candidate=candidate, reference=kind, metric=metric,
                    delta_candidate_minus_reference=float(delta.mean()), ci95_low=float(lo), ci95_high=float(hi),
                    n_worlds=len(delta), inference="descriptive conditional on two fitted seeds; no multiplicity adjustment"))
    pd.DataFrame(comparisons).to_csv(dest/"paired.csv", index=False)
    save(dest/"counts.json", dict(test_episodes=len(df), independent_worlds=df.scenario_id.nunique()))
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["develop", "confirm", "report"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[301, 302])
    parser.add_argument("--methods", nargs="+", default=METHODS)
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.output, args.methods, args.seeds, args.updates, args.seed_offset)
    elif args.stage == "confirm":
        confirm(args.output)
    else:
        report(args.output)


if __name__ == "__main__":
    main()
