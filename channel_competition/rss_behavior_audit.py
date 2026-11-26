"""Read archived physical trajectories and compare frozen ablations at the base-layout level."""
import json
from pathlib import Path, PureWindowsPath

import numpy as np

from channel_competition.paper_benchmark import TRAIN_SEEDS
from channel_competition.rss_p1_summary import FAMILIES, compare, describe, ordered_runs, read
from common.experiment import save_json

ROOT = Path("runs/rss_supplement/local_audit")
ARCHIVE = Path("runs/paper_v3/heldout100")
P0 = Path("runs/rss_supplement/p0/heldout100_ablations")


def relocated(source):
    parts = PureWindowsPath(source).parts
    return Path(*parts[parts.index("runs"):])


def motion(row):
    path = relocated(row["source"])
    if not path.is_file():
        return {}
    with np.load(path) as data:
        t = data["time"]
        dt = np.diff(t, append=row["elapsed_s"])
        if np.any(dt <= 0):
            raise ValueError(f"Invalid sampling clock in {path}")
        yaw = np.sign(data["true_twist"][:, 1])
        yaw = yaw[yaw != 0]
        result = dict(flips_s=np.count_nonzero(np.diff(yaw)) / dt.sum(),
                      slow_s=dt[data["true_speed_mps"] < .10].sum())
        if row["pattern"] == "symmetric_wall":
            y = data["pose"][:, 1]
            side = np.where(abs(y) > .25, np.sign(y), 0)
            breaks = np.r_[0, np.flatnonzero(np.diff(side)) + 1, len(t)]
            if side[-1]:
                result["commit_until_end_s"] = float(t[breaks[-2]])
            for i, j in zip(breaks[:-1], breaks[1:]):
                if side[i] and dt[i:j].sum() >= 1. - 1e-9:
                    result["commit_s"] = float(t[i])
                    break
        return result


def describe_motion(rows):
    out = describe(rows)
    near = sum(r["safe_completed"] and r["min_clearance_m"] < .05 for r in rows)
    out.update(near_misses=near, near_miss_per_episode=near / len(rows),
               near_miss_per_pass=near / out["passed"] if out["passed"] else None)
    for key in ("flips_s", "slow_s", "commit_s", "commit_until_end_s"):
        values = [r["motion"][key] for r in rows if key in r["motion"]]
        out[key] = dict(n=len(values), mean=float(np.mean(values)) if values else None)
    return out


def sorted_cases():
    cases = read(ARCHIVE / "manifest.json")["cases"]
    return sorted(cases, key=lambda c: (FAMILIES.index(c["family"]), c["pair"], c["spec"]["name"]))


def main():
    cases = sorted_cases()
    episodes = []
    for root in (ARCHIVE, P0, ROOT / "heldout100_bio"):
        episodes.extend(read(root / "benchmark_summary.json")["episodes"])
    methods = ("flynav_core", "core_single_timescale", "core_no_pfl3", "core_no_mutual_inhib",
               "core_no_self_excit", "core_no_intent", "core_no_intent_no_mutual_inhib",
               "core_m2_no_aperture_corridor", "core_m2_single_scale", "core_undirected_yield",
               "core_global_clamp", "core_no_yield_memory")
    present = {r["preset"] for r in episodes}
    results = {}
    draws = np.random.default_rng(101).integers(0, 10, (10000, 5, 10))
    multi = {"flynav_core", "core_single_timescale", "core_no_pfl3", "core_no_mutual_inhib",
             "core_no_intent_no_mutual_inhib"}
    if read(ROOT / "self_excit_decision.json")["extend"]:
        multi.add("core_no_self_excit")
    for method in methods:
        seeds = TRAIN_SEEDS if method in multi else (101,)
        names = []
        for seed in seeds:
            name = f"{method}_s{seed}"
            if seed == 101 and name not in present:
                name = method
            names.append(name)
        runs = ordered_runs(episodes, names, cases)
        full = ordered_runs(episodes, [f"flynav_core_s{s}" for s in seeds], cases)
        rows = [dict(r, motion=motion(r)) for run in runs for r in run]
        clusters = np.array([r["safe_completed"] for r in rows]).reshape(-1, 5, 10, 2).mean((0, 3))
        boot = clusters[np.arange(5)[None, :, None], draws].mean((1, 2))
        results[method] = dict(presets=names, **describe_motion(rows), pass_ci95=np.quantile(boot,[.025,.975]).tolist(),
                               paired=compare(runs, full, draws))
        for field in ("family", "pattern"):
            results[method][field] = {key: describe_motion([r for r in rows if r[field] == key])
                                      for key in sorted({r[field] for r in rows})}
    # No-intent alone is available only for seed 101, so the factorial contrast
    # uses four matched s101 arms and keeps the mirror pairs intact.
    arms = ["flynav_core_s101", "core_no_intent", "core_no_mutual_inhib_s101", "core_no_intent_no_mutual_inhib_s101"]
    factorial_runs = ordered_runs(episodes, arms, cases)
    passed = np.array([[r["safe_completed"] for r in run] for run in factorial_runs], dtype=float)
    interaction = (passed[3] - passed[2] - passed[1] + passed[0]).reshape(5, 10, 2).mean(2) * 100
    sampled = interaction[np.arange(5)[None, :, None], draws].mean((1, 2))
    factorial = dict(presets=arms, contrast="both minus no-mutual minus no-intent plus full (s101)",
                     delta_pp=float(interaction.mean()), ci95_pp=np.quantile(sampled,[.025,.975]).tolist(),
                     by_family_pp=dict(zip(FAMILIES,interaction.mean(1).tolist())))
    save_json(ROOT / "mechanism_matrix.json", dict(methods=results, factorial_s101=factorial, bootstrap_seed=101, replicates=10000,
              definitions="Episode means. True yaw-rate sign changes across successive nonzero samples per second, including gait oscillations. Slow time uses planar true speed. Wall commitment requires one continuous second on the same side beyond 0.25 m world y; mean among observed commitments. commit_until_end_s additionally requires staying on that side through episode end. Denominators reported per metric. Bootstrap stratifies families, resamples ten base layouts with mirrors and seeds intact. Clearance uses all episodes."))


if __name__ == "__main__":
    main()
