"""Prepare round-zero inputs and summarize the paired RSS P0 evaluations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.stats import wilcoxon

from channel_competition.paper_benchmark import P0_ABLATIONS, P0_INITIAL, TRAINED
from channel_competition.paper_statistics import rate
from common.experiment import save_json


ROOT = Path("runs/rss_supplement/p0")
FORMAL = Path("runs/paper_v3")
FULL = "flynav_core_s101"
FAMILIES = ("static_clutter", "competing_walls", "dynamic_crossing", "returning_and_rear", "dense_mixed")
FLAGS = ("collision", "timeout", "boundary", "tilt", "fallen")
BOOTSTRAP_SEED = 101


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(root):
    import torch

    folder = root / "init_models"
    folder.mkdir(parents=True, exist_ok=True)
    origins = {}
    for method, name in zip(TRAINED, P0_INITIAL):
        source = FORMAL / "train" / method / "seed_101/round_000.pt"
        archived = FORMAL / "physical_validation/initial_models" / f"{method}_s101.pt"
        state = torch.load(source, map_location="cpu", weights_only=True)
        if (source.read_bytes() != archived.read_bytes() or state["round_index"] != 0
                or state["training"]["seed"] != 101 or state["curves"][-1]["optimizer_steps"] != 0
                or state["optimizer"]["state"]):
            raise ValueError(f"Inconsistent round-zero records for {method}")
        destination = folder / f"{name}.pt"
        if not destination.exists():
            shutil.copyfile(source, destination)
        elif destination.read_bytes() != source.read_bytes():
            raise ValueError(f"Different initialization already exists at {destination}")
        origins[name] = dict(source=source.as_posix(), identical_archive=archived.as_posix(), seed=101, round=0, updates=0)
    save_json(folder / "origins.json", origins)


def learning(root):
    source = Path("channel_competition/evidence/flynav_core/learning_curves.json")
    data = read(source)
    rows, groups = [], defaultdict(list)
    for row in data["rows"]:
        method, seed = row["method"], row["seed"]
        if method not in TRAINED:
            continue
        record = {k: row[k] for k in ("method", "seed", "round", "environment_steps", "optimizer_steps",
                                       "passed", "n", "contacts", "pass_rate", "contact_rate")}
        checkpoint = FORMAL / "train" / method / f"seed_{seed}/round_{row['round']:03d}.pt"
        record["checkpoint"] = checkpoint.as_posix() if checkpoint.is_file() else None
        rows.append(record)
        groups[method, row["environment_steps"]].append(record)
    aggregate = []
    for (method, steps), group in sorted(groups.items()):
        aggregate.append(dict(method=method, environment_steps=steps, seeds=[r["seed"] for r in group],
                              **{f"{key}_{stat}": float(func([r[key] for r in group]))
                                 for key in ("pass_rate", "contact_rate")
                                 for stat, func in (("mean", np.mean), ("sample_sd", lambda x: np.std(x, ddof=1)))}))
    save_json(root / "learning_curve_summary.json", dict(source=source.as_posix(),
              scope="Intermediate curves are fixed validation40 proxy rollouts. Physical validation40 uses the published endpoints only.",
              validation_layout_seed=data["validation_layout_seed"], rows=rows, across_seeds=aggregate,
              physical_validation40=data["physical_validation40"]["methods"]))


def metrics(rows):
    gaps = np.array([r["min_clearance_m"] for r in rows])
    reasons = Counter("+".join(k for k in FLAGS if r[k]) or "other" for r in rows if not r["safe_completed"])
    return dict(pass_rate=rate(sum(r["safe_completed"] for r in rows), len(rows)),
                failure_flags={k: sum(r[k] for r in rows) for k in FLAGS}, exclusive_failure_combinations=dict(reasons),
                min_clearance_m=float(gaps.min()), median_episode_min_m=float(np.median(gaps)),
                mean_episode_min_m=float(gaps.mean()))


def paired(rows, full, samples):
    by_case = {r["case"]: r for r in rows}
    if len(rows) != 100 or set(by_case) != {r["case"] for r in full}:
        raise ValueError("The complete one-to-one heldout100 case pairing is required")
    passed, gap = [], []
    for family in FAMILIES:
        clusters = defaultdict(list)
        for ref in full:
            if ref["family"] == family:
                row = by_case[ref["case"]]
                if any(row[key] != ref[key] for key in ("layout_pair", "physics_seed", "intent_seed", "family", "pattern")):
                    raise ValueError(f"Unmatched physical case {row['case']}")
                clusters[ref["layout_pair"]].append((row, ref))
        if len(clusters) != 10 or any(len(members) != 2 for members in clusters.values()):
            raise ValueError("The family must have ten mirror pairs")
        pairs = [clusters[k] for k in sorted(clusters)]
        passed.append([np.mean([int(r["safe_completed"])-int(s["safe_completed"]) for r,s in pair]) for pair in pairs])
        gap.extend(np.mean([r["min_clearance_m"]-s["min_clearance_m"] for r,s in pair]) for pair in pairs)
    values = np.array(passed) * 100
    boot = values[np.arange(5)[None, :, None], samples].mean(axis=(1, 2))
    delta = values.mean()
    extreme = np.abs(boot - delta) >= abs(delta) - 1e-10
    g = np.asarray(gap)
    # Round at numerical precision below any geometric resolution before ranking ties.
    ranked = np.round(g, 12)
    test = wilcoxon(ranked, alternative="two-sided", zero_method="wilcox") if ranked.any() else None
    return dict(delta_pp=float(delta), ci95_pp=np.quantile(boot, [.025,.975]).tolist(),
                bootstrap_two_sided_p=float((1+extreme.sum())/(len(boot)+1)), clearance_wilcoxon=dict(
                    n_layouts=len(g), n_nonzero=int(np.count_nonzero(ranked)), mean_paired_difference_m=float(g.mean()),
                    median_paired_difference_m=float(np.median(g)), statistic=float(test.statistic) if test else 0.,
                    p=float(test.pvalue) if test else 1.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--prepare", action="store_true", help="Copy archived, untrained checkpoints and extract curves")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    learning(root)
    if args.prepare:
        prepare(root)
        return
    previous = read(FORMAL / "heldout100/benchmark_summary.json")["episodes"]
    full = [r for r in previous if r["preset"] == FULL]
    if len(full) != 100:
        raise ValueError("Missing published full method")
    results = {}
    sources = [(FULL, full)] + [("core_global_clamp", [r for r in previous if r["preset"] == "core_global_clamp"])]
    for run, methods in (("heldout100_init", P0_INITIAL), ("heldout100_ablations", P0_ABLATIONS)):
        episodes = read(root / run / "benchmark_summary.json")["episodes"]
        sources.extend((method, [r for r in episodes if r["preset"] == method]) for method in methods)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 10, (10000,5,10))
    for name, rows in sources:
        results[name] = dict(**metrics(rows), families={f: metrics([r for r in rows if r["family"] == f]) for f in FAMILIES},
                             patterns={p: metrics([r for r in rows if r["pattern"] == p]) for p in sorted({r["pattern"] for r in rows})},
                             paired_vs_full=paired(rows, full, draws))
    save_json(root / "p0_summary.json", dict(reference=FULL, bootstrap_seed=BOOTSTRAP_SEED, replicates=len(draws),
              estimand="Variant minus finalized seed 101. Sample ten paired base layouts with replacement within each of five families, preserve both mirrors. Percentile CI; null-centered two-sided bootstrap p with plus-one correction. Two-sided Wilcoxon on the 50 paired differences in two-mirror mean minimum clearance, including failed episodes. Unadjusted p values.",
              methods=results))


if __name__ == "__main__":
    main()
