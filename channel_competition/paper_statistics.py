"""Paired inference and auditable summaries of physical and field-proxy experiments."""

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import binomtest, wilcoxon

from channel_competition.paper_benchmark import TRAIN_SEEDS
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
                                             for f in FAMILIES if any(r["family"] == f for r in rows)},
                by_pattern={p: metrics([r for r in rows if r.get("pattern") == p])
                            for p in sorted({r["pattern"] for r in rows if r.get("pattern")})})


def wilcoxon_pair(a, b):
    difference = np.asarray(a) - np.asarray(b)
    if not len(difference):
        return dict(n=0, p=None, median_difference=None)
    if np.all(difference == 0.0):
        return dict(n=len(difference), p=1.0, median_difference=0.0)
    return dict(n=len(difference), p=float(wilcoxon(difference, alternative="two-sided", method="auto").pvalue),
                median_difference=float(np.median(difference)))


def paired(left, right, *, by_seed=False):
    def index(records):
        return {((r["preset"].rsplit("_s", 1)[1], r["case"]) if by_seed else r["case"]): r for r in records}
    first, second = index(left), index(right)
    if len(first) != len(left) or len(second) != len(right) or first.keys() != second.keys():
        raise ValueError("Paired outcomes need unique, identical case keys in both groups")
    pairs = [(first[k], second[k]) for k in sorted(first)]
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


def adjust_holm(entries):
    order = sorted((t for t in entries if t["p"] is not None), key=lambda t: t["p"])
    previous = 0.0
    for i, row in enumerate(order):
        previous = max(previous, min(1.0, (len(order) - i) * row["p"]))
        row["p_holm"] = previous


def holm(tests):
    adjust_holm(row["mcnemar"] for row in tests.values())


def aggregate_seeds(groups):
    mean = series([r for records in groups.values() for r in records])
    by_seed = {str(seed): series(rows) for seed, rows in groups.items()}
    targets = [(mean, list(by_seed.values()))]
    for subgroups in ("by_family", "by_pattern"):
        targets += [(row, [s[subgroups][key] for s in by_seed.values()]) for key, row in mean[subgroups].items()]
    for target, entries in targets:
        for key in ("safe_pass", "contact", "timeout", "boundary", "tilt", "fall"):
            values = [s[key]["rate"] for s in entries]
            target[key].update(seed_mean=float(np.mean(values)),
                               seed_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)
    mean["by_seed"] = by_seed
    return mean


def tables_for_benchmark(benchmark):
    """Summarize DorsoNav and pair each intervention with its seed-matched policy."""
    episodes = benchmark["episodes"]
    if benchmark["suite"] != "heldout100":
        raise ValueError("The formal analysis requires heldout100")
    data = {name: [row for row in episodes if row["preset"] == name] for name in benchmark["controllers"]}
    controls = {seed: data[f"flynav_core_s{seed}"] for seed in TRAIN_SEEDS}
    cases = {row["case"] for row in controls[101]}
    if len(cases) != 100 or any(len(rows) != 100 or {r["case"] for r in rows} != cases for rows in data.values()):
        raise ValueError("Expected 100 matched episodes for each controller")
    layout = {row["case"]: (row["family"], row["layout_pair"]) for row in controls[101]}
    families = [[key for key in sorted(set(layout.values())) if key[0] == family] for family in FAMILIES]
    keys = [key for group in families for key in group]
    if any(len(group) != 10 for group in families) or any(list(layout.values()).count(key) != 2 for key in keys):
        raise ValueError("Expected ten mirrored base layouts in each of five families")
    if any(layout[r["case"]] != (r["family"], r["layout_pair"]) for r in episodes):
        raise ValueError("Layout identity differs between paired controllers")

    def clusters(rows, field):
        cells = {key: [] for key in keys}
        for row in rows:
            cells[layout[row["case"]]].append(row[field])
        return np.array([np.mean(cells[key]) for key in keys]).reshape(5, 10)

    samples = np.random.default_rng(101).integers(0, 10, (10000, 5, 10))
    def resampled_means(values):
        return values[np.arange(5)[None, :, None], samples].mean(axis=(1, 2))

    pooled = [row for group in controls.values() for row in group]
    policy = aggregate_seeds(controls)
    policy["safe_pass"]["layout_ci95"] = np.quantile(
        resampled_means(clusters(pooled, "safe_completed")), [.025,.975]).tolist()
    comparisons = {}
    for name, group in data.items():
        if name in {f"flynav_core_s{s}" for s in TRAIN_SEEDS}:
            continue
        seed_suffix = name.rsplit("_s", 1)[-1]
        seed = int(seed_suffix) if seed_suffix.isdecimal() else 101
        reference = controls[seed]
        delta = 100 * (clusters(group, "safe_completed") - clusters(reference, "safe_completed"))
        draws = resampled_means(delta)
        estimate = float(delta.mean())
        gap = clusters(group, "min_clearance_m") - clusters(reference, "min_clearance_m")
        comparisons[name] = dict(reference_seed=seed, delta_pp=estimate,
            ci95_pp=np.quantile(draws, [.025,.975]).tolist(),
            two_sided_p=float((1+np.count_nonzero(abs(draws-estimate) >= abs(estimate)-1e-10))/(len(draws)+1)),
            clearance_wilcoxon=wilcoxon_pair(gap.ravel().round(12), np.zeros(50)))
    protocol = dict(distinct_layouts=50, resamples=10000, bootstrap_seed=101, families=list(FAMILIES),
                    interval="Percentile, stratified by family, keeping mirrors and training seeds paired.")
    return (dict(protocol=protocol, methods={"flynav_core": policy}),
            dict(methods={k:series(v) for k,v in data.items()}, paired_vs_full=comparisons))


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
    table = dict(scope=experiment["scope"], checkpoint=experiment["checkpoint"],
                historical_source=experiment.get("historical_source"),
                egress_checkpoint=experiment.get("egress_checkpoint"), contour_checkpoint=experiment.get("contour_checkpoint"),
                response_tau_delay_gain=experiment["response_tau_delay_gain"],
                methods=summary, episodes=experiment["episodes"])
    if any("four_obstacles_causal_traverse" in m["tasks"] for m in summary.values()):
        table["analysis_round"] = "3.5"
        table["protocols"] = dict(
            four_obstacles="Historical 11 valid cold starts, plus one initial overlap. Recorded-box or complete-box input, original boundary.",
            four_obstacles_noisy="Historical eight perturbed geometry and noisy-occlusion conditions, original boundary.",
            single_obstacle_rejoin="Recorded first-trial proposals and one closed-loop obstacle bypass with line rejoin.",
            four_obstacles_causal_traverse="Three nominal visible-ray layouts and eight noisy visible-ray trials, fixed physical "
                "boxes, current simulated pose, start at zero. Forward boundary is at least one body length plus 0.31 m beyond clearance.",
            four_obstacles_shadow_takeover="Three layouts by three start times, eight valid plus one initial overlap. "
                "Positive starts warm up on real frames through handover, followed by pose-conditioned ray observations.")
    return table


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
    parser.add_argument("--go2w", type=Path)
    parser.add_argument("--curves", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latency", type=Path, help="Serial CPU benchmark on matched pilot layouts")
    parser.add_argument("--transfer-reference", type=Path, help="Previous Table 3 with the frozen adapters' legged transfer results")
    args = parser.parse_args()
    load = lambda path: json.loads(path.read_text(encoding="utf-8"))
    benchmark = load(args.benchmark)
    main_table, ablations = tables_for_benchmark(benchmark)
    if args.latency:
        serial = load(args.latency)
        main_table["serial_cpu_latency"] = serial
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {"table1_main": main_table, "table2_ablations": ablations}
    if args.go2w:
        tables["table3_go2w_pure_neural"] = table_for_go2w(load(args.go2w))
        if args.transfer_reference:
            tables["table3_go2w_pure_neural"]["legged_transfer"] = load(args.transfer_reference)["legged_transfer"]
    if args.curves:
        tables["learning_curves"] = curves_with_intervals(load(args.curves))
    for name, table in tables.items():
        save_json(args.output / f"{name}.json", table)
    for name, row in main_table["methods"].items():
        value = row["safe_pass"]
        print(name, f"{value['count']}/{value['n']}", value["layout_ci95"], f"{row['mean_decision_ms']:.3f} ms")


if __name__ == "__main__":
    main()
