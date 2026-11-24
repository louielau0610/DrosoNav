"""Paired inference and auditable summaries of physical and field-proxy experiments."""

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import binomtest, wilcoxon

from channel_competition.paper_benchmark import CORE_ABLATIONS, FORMAL_BASELINES, TRAIN_SEEDS, TRAINED
from channel_competition.paper_worlds import FAMILIES
from common.experiment import save_json


def rate(k, n):
    """Descriptive Wilson 95% interval for the stated episode denominator."""
    if n == 0:
        return dict(n=0, count=0, rate=None, wilson95=None)
    p = k / n
    z = NormalDist().inv_cdf(0.975)
    z2 = z * z / n
    center = (p + 0.5 * z2) / (1 + z2)
    radius = z * np.sqrt(p * (1 - p) / n + z2 / (4 * n)) / (1 + z2)
    return dict(n=n, count=int(k), rate=p,
                wilson95=[0.0 if not k else float(center - radius), 1.0 if k == n else float(center + radius)])


def mean_or_none(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def metrics(rows):
    passed = [r for r in rows if r["safe_completed"]]
    out = {name: rate(sum(bool(r[field]) for r in rows), len(rows)) for name, field in (
        ("safe_pass", "safe_completed"), ("contact", "collision"), ("timeout", "timeout"),
        ("boundary", "boundary"), ("tilt", "tilt"), ("fall", "fallen"),
    )}
    out.update(
        mean_success_time_s=mean_or_none(r["completion_time_s"] for r in passed),
        mean_episode_min_clearance_m=mean_or_none(r["min_clearance_m"] for r in rows),
        worst_clearance_m=min(r["min_clearance_m"] for r in rows),
        mean_decision_ms=mean_or_none(r["mean_ms"] for r in rows),
        episode_p95_mean_ms=mean_or_none(r["p95_ms"] for r in rows),
        mean_state_to_command_tick_ms=mean_or_none(r["state_neural_mean_ms"] for r in rows),
        decisions_over_100_ms=rate(sum(r["decisions_over_100_ms"] for r in rows), sum(r["decisions"] for r in rows)),
        params=rows[0]["params"],
    )
    return out


def series(rows):
    return dict(**metrics(rows), by_family={f: metrics([r for r in rows if r["family"] == f])
                                             for f in FAMILIES if any(r["family"] == f for r in rows)})


def wilcoxon_pair(a, b):
    difference = np.asarray(a) - np.asarray(b)
    if not len(difference):
        return dict(n=0, p=None, median_difference=None)
    if np.all(difference == 0.0):
        return dict(n=len(difference), p=1.0, median_difference=0.0)
    return dict(n=len(difference), p=float(wilcoxon(difference, alternative="two-sided", method="auto").pvalue),
                median_difference=float(np.median(difference)))


def paired(left, right):
    first = {r["case"]: r for r in left}
    second = {r["case"]: r for r in right}
    pairs = [(first[k], second[k]) for k in sorted(first.keys() & second.keys())]
    a_only = sum(a["safe_completed"] and not b["safe_completed"] for a, b in pairs)
    b_only = sum(b["safe_completed"] and not a["safe_completed"] for a, b in pairs)
    both = [(a, b) for a, b in pairs if a["safe_completed"] and b["safe_completed"]]
    p = float(binomtest(a_only, a_only + b_only).pvalue) if a_only + b_only else 1.0
    continuous = {}
    for key, field, group in (
        ("completion_time_s", "completion_time_s", both),
        ("min_clearance_m", "min_clearance_m", pairs), ("decision_ms", "mean_ms", pairs),
    ):
        continuous[key] = wilcoxon_pair([x[field] for x, _ in group], [y[field] for _, y in group])
    return dict(
        n=len(pairs), mcnemar=dict(ours_only=a_only, other_only=b_only, both_pass=len(both), p=p),
        wilcoxon=continuous,
    )


def holm(tests):
    order = sorted(tests.values(), key=lambda t: t["mcnemar"]["p"])
    previous = 0.0
    for i, row in enumerate(order):
        previous = max(previous, min(1.0, (len(order) - i) * row["mcnemar"]["p"]))
        row["mcnemar"]["p_holm"] = previous


def aggregate_seeds(groups):
    mean = series([r for records in groups.values() for r in records])
    by_seed = {str(seed): series(rows) for seed, rows in groups.items()}
    for target, entries in [(mean, list(by_seed.values())), *(
        (v, [s["by_family"][f] for s in by_seed.values()]) for f, v in mean["by_family"].items()
    )]:
        for key in ("safe_pass", "contact", "timeout", "boundary", "tilt", "fall"):
            values = [s[key]["rate"] for s in entries]
            target[key].update(seed_mean=float(np.mean(values)),
                               seed_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)
    mean["by_seed"] = by_seed
    return mean


def tables_for_benchmark(benchmark):
    rows = benchmark["episodes"]
    data = {label: [r for r in rows if r["preset"] == label] for label in benchmark["controllers"]}
    expected = {r["case"] for r in rows}
    if benchmark["suite"] != "heldout100" or len(expected) != 100 or any(
        len(r) != 100 or {x["case"] for x in r} != expected for r in data.values()
    ):
        raise ValueError("Tables 1 and 2 require all 100 paired episodes for each included method")
    by_method = {
        method: aggregate_seeds({seed: data[f"{method}_s{seed}"] for seed in TRAIN_SEEDS}) for method in TRAINED
    }
    by_method.update({name: series(data[name]) for name in FORMAL_BASELINES})
    per_seed, f4 = {}, {}
    for seed in TRAIN_SEEDS:
        ours = data[f"flynav_core_s{seed}"]
        baselines = {name: data[name] for name in FORMAL_BASELINES}
        baselines.update({name: data[f"{name}_s{seed}"] for name in TRAINED[1:]})
        per_seed[str(seed)] = {name: paired(ours, baseline) for name, baseline in baselines.items()}
        holm(per_seed[str(seed)])
        family = "returning_and_rear"
        f4[str(seed)] = paired([r for r in ours if r["family"] == family],
                               [r for r in data["astar_dynamic_mppi"] if r["family"] == family])
    base = data["flynav_core_s101"]
    ablations = ("flynav_core_s101", *CORE_ABLATIONS, "flynav_core_u4_s101", "flynav_core_u16_s101")
    matrix = {name: series(data[name]) for name in ablations}
    ablation_tests = {name: paired(base, data[name]) for name in ablations if name != "flynav_core_s101"}
    holm(ablation_tests)
    scope = dict(
        episodes_per_seed=100, distinct_layouts=50, mirror_pairs=True,
        safe_pass="MuJoCo whole-body obstacle-region clearance without contact, boundary excursion or excessive tilt",
        latency="CPU decision update including native input encoding, excluding the shared estimator, held steps and trace serialization",
        sampling="Wilson intervals use episode counts. Reflections and repeated layout evaluations across training seeds are correlated.",
        pairing="Exact two-sided McNemar and two-sided paired Wilcoxon. Completion time uses mutual safe passes.",
        seed_primary=101,
    )
    return (
        dict(protocol=scope, methods=by_method, paired_by_training_seed=per_seed, f4_mppi_by_training_seed=f4),
        dict(protocol=scope, methods=matrix, paired_vs_full=ablation_tests),
    )


def table_for_go2w(experiment):
    summary = {}
    for method in dict.fromkeys(row["method"] for row in experiment["episodes"]):
        rows = [r for r in experiment["episodes"] if r["method"] == method]
        parts = {}
        for task in dict.fromkeys(row["task"] for row in rows):
            episodes = [r for r in rows if r["task"] == task]
            valid = [r for r in episodes if r["outcome"] != "initial_overlap"]
            successes = [r for r in valid if r["passed"]]
            parts[task] = dict(
                safe_pass=rate(len(successes), len(valid)),
                overlap=rate(sum(r["outcome"] == "overlap" for r in valid), len(valid)),
                outside=rate(sum(r["outcome"] == "outside" for r in valid), len(valid)),
                timeout=rate(sum(r["outcome"] == "timeout" for r in valid), len(valid)),
                initial_overlap=sum(r["outcome"] == "initial_overlap" for r in episodes),
                min_gap_m=min(r["min_axis_gap_m"] for r in valid),
                min_pass_gap_m=min((r["min_axis_gap_m"] for r in successes), default=None),
                min_boundary_gap_m=min(r["min_boundary_gap_m"] for r in valid),
                mean_decision_ms=mean_or_none(r["controller_mean_ms"] for r in valid if r["controller_mean_ms"] is not None),
                mean_success_time_s=mean_or_none(r["elapsed_s"] for r in successes),
            )
        summary[method] = dict(params=rows[0]["params"], region_readout_params=rows[0]["region_readout_params"],
                               tasks=parts)
    return dict(scope=experiment["scope"], checkpoint=experiment["checkpoint"],
                egress_checkpoint=experiment.get("egress_checkpoint"), response_tau_delay_gain=experiment["response_tau_delay_gain"],
                methods=summary, episodes=experiment["episodes"])


def curves_with_intervals(curves):
    for row in curves["rows"]:
        row["safe_pass_wilson95"] = rate(row["passed"], row["n"])["wilson95"]
        row["contact_wilson95"] = rate(row["contacts"], row["n"])["wilson95"]
        for family in row["by_family"].values():
            family["safe_pass_wilson95"] = rate(family["passed"], family["n"])["wilson95"]
            family["contact_wilson95"] = rate(family["contacts"], family["n"])["wilson95"]
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--go2w", type=Path, required=True)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    load = lambda path: json.loads(path.read_text(encoding="utf-8"))
    main_table, ablations = tables_for_benchmark(load(args.benchmark))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("table1_main", main_table), ("table2_ablations", ablations),
        ("table3_go2w_pure_neural", table_for_go2w(load(args.go2w))),
        ("learning_curves", curves_with_intervals(load(args.curves))),
    ):
        save_json(args.output / f"{name}.json", table)
    for name, row in main_table["methods"].items():
        value = row["safe_pass"]
        print(name, f"{value['count']}/{value['n']}", value["wilson95"], f"{row['mean_decision_ms']:.3f} ms")


if __name__ == "__main__":
    main()
