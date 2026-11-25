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


def mirror_pair_intervals(data):
    """Resample the ten layout pairs within each family, keeping trained seeds fixed."""
    rng = np.random.default_rng(7483)
    samples = rng.integers(0, 10, size=(10000, len(FAMILIES), 10))
    draws, observed = {}, {}
    for method in (*TRAINED, *FORMAL_BASELINES):
        rows = ([row for seed in TRAIN_SEEDS for row in data[f"{method}_s{seed}"]]
                if method in TRAINED else data[method])
        pair_values = []
        for family in FAMILIES:
            groups = {}
            for row in rows:
                if row["family"] == family:
                    groups.setdefault(row["layout_pair"], []).append(float(row["safe_completed"]))
            pair_values.append([np.mean(groups[key]) for key in sorted(groups)])
        values = np.asarray(pair_values)
        draws[method] = values[np.arange(len(FAMILIES))[None,:,None], samples].mean(2)
        observed[method] = values.mean(1)
    def effect(distribution, estimate):
        # Bootstrap distribution recentered under H0: paired mean difference is zero.
        extreme = np.abs(distribution-estimate) >= abs(estimate)-1e-12
        return dict(difference=float(estimate), ci95=np.quantile(distribution,[.025,.975]).tolist(),
                    ci99=np.quantile(distribution,[.005,.995]).tolist(),
                    p_empirical=float((1+extreme.sum())/(len(distribution)+1)))
    contrasts = {}
    for method in (*TRAINED[1:], *FORMAL_BASELINES):
        diff = draws["flynav_core"]-draws[method]
        estimate = observed["flynav_core"]-observed[method]
        contrasts[method] = effect(diff.mean(1),estimate.mean())
    f4 = FAMILIES.index("returning_and_rear")
    other = "astar_dynamic_mppi"
    returning = effect(draws["flynav_core"][:,f4]-draws[other][:,f4], observed["flynav_core"][f4]-observed[other][f4])
    returning.update(base_layouts=10, reflected_cases=20, replicates=len(samples), comparator=other)
    return dict(replicates=len(samples), seed=7483, base_layouts=50,
                scope="Percentile intervals resample 10 base layouts within each family with replacement. "
                      "All methods, training seeds and reflections stay paired. Training seeds are fixed. "
                      "Deterministic baselines enter each case once. Two-sided empirical p uses the absolute "
                      "centered bootstrap difference with a plus-one correction.",
                safe_pass95={m:np.quantile(x.mean(1),[.025,.975]).tolist() for m,x in draws.items()},
                paired_ours_minus_other95={m:x["ci95"] for m,x in contrasts.items()},
                paired_differences=contrasts, f4_mppi_pooled=returning)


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
    holm(f4)
    base = data["flynav_core_s101"]
    ablations = ("flynav_core_s101", *(name for name in CORE_ABLATIONS if name in data), "flynav_core_u4_s101", "flynav_core_u16_s101")
    matrix = {name: series(data[name]) for name in ablations}
    ablation_tests = {name: paired(base, data[name]) for name in ablations if name != "flynav_core_s101"}
    holm(ablation_tests)
    mechanism_tests = {}
    for name, group, key in (("core_unit_population", "family", "competing_walls"),
                             ("core_unit_population", "pattern", "staggered"),
                             ("core_unit_population", "family", "dense_mixed"),
                             ("core_no_intent", "family", "competing_walls"),
                             ("core_no_intent", "pattern", "symmetric_wall"),
                             ("core_global_clamp", "family", "returning_and_rear"),
                             ("core_global_clamp", "pattern", "rear")):
        if name not in data:
            continue
        mechanism_tests[f"{name}_{key}"] = paired([r for r in base if r[group] == key],
                                                  [r for r in data[name] if r[group] == key])
    holm(mechanism_tests)
    dense_exploratory = {
        name: paired([r for r in base if r["family"] == "dense_mixed"],
                     [r for r in data[name] if r["family"] == "dense_mixed"])
        for name in ("core_single_timescale", "core_no_intent") if name in data
    }
    holm(dense_exploratory)
    scope = dict(
        episodes_per_seed=100, distinct_layouts=50, mirror_pairs=True,
        protocol_round=benchmark.get("protocol_round", 1), layout_seed=benchmark.get("layout_seed"),
        safe_pass="MuJoCo whole-body obstacle-region clearance without contact, boundary excursion or excessive tilt",
        latency="CPU decision update including native input encoding, excluding the shared estimator, held steps and trace serialization",
        sampling="Wilson intervals use episode counts. Reflections and repeated layout evaluations across training seeds are correlated.",
        pairing="Exact two-sided McNemar and two-sided paired Wilcoxon. Completion time uses mutual safe passes. "
                "Holm adjusts binary tests across comparators within each seed, separately across the three F4 "
                "seed comparisons, the overall ablations and the mechanism subgroups. Pooled tests pair (seed, case). "
                "Holm corrects the two learned comparators separately for each pooled endpoint.",
        seed_primary=101,
    )
    if "core_no_intent" in data:
        scope.update(analysis_round="3.5", evaluated_configurations=len(data), heldout_episodes=len(rows))
    main = dict(protocol=scope, methods=by_method, paired_by_training_seed=per_seed, f4_mppi_by_training_seed=f4)
    if scope["protocol_round"] >= 3:
        def pooled(name):
            return [row for seed in TRAIN_SEEDS for row in data[f"{name}_s{seed}"]]
        comparisons = {name: paired(pooled("flynav_core"), pooled(name), by_seed=True) for name in TRAINED[1:]}
        holm(comparisons)
        for field in ("completion_time_s", "min_clearance_m", "decision_ms"):
            adjust_holm(row["wilcoxon"][field] for row in comparisons.values())
        main["paired_pooled_across_seeds"] = comparisons
        main["layout_pair_bootstrap"] = mirror_pair_intervals(data)
        main["f4_mppi_pooled"] = main["layout_pair_bootstrap"]["f4_mppi_pooled"]
        witnesses = {}
        for row in rows:
            if row["safe_completed"] and row["case"] not in witnesses:
                witnesses[row["case"]] = dict(method=row["preset"], trajectory=row["source"])
        main["observed_layout_feasibility"] = dict(passed_by_some_controller=rate(len(witnesses), len(expected)),
                                                    without_witness=sorted(expected-witnesses.keys()),
                                                    witnesses=witnesses)
    return (
        main,
        dict(protocol=scope, methods=matrix, paired_vs_full=ablation_tests, mechanism_subgroups=mechanism_tests,
             dense_motor_and_intent_exploratory=dense_exploratory),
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
    if not all("episodes" in r for r in curves["rows"]):
        return curves
    # Integrate each validation case over the same checkpoints before pairing.
    comparisons = {}
    for seed in TRAIN_SEEDS:
        by_model = {name: sorted((r for r in curves["rows"] if r["method"] == name and r["seed"] == seed),
                                 key=lambda r: r["environment_steps"]) for name in TRAINED}
        if not all(by_model.values()):
            continue
        x = np.asarray([r["environment_steps"] for r in by_model["flynav_core"]], dtype=float)
        if len(x) < 2:
            continue
        cases = sorted(e["case"] for e in by_model["flynav_core"][0]["episodes"])
        areas = {}
        for method, rows in by_model.items():
            if [r["environment_steps"] for r in rows] != x.tolist():
                raise ValueError("Validation efficiency comparisons require a common training budget")
            outcomes = [{e["case"]: float(e["safe"]) for e in row["episodes"]} for row in rows]
            y = np.asarray([[score[c] for c in cases] for score in outcomes])
            areas[method] = ((y[1:]+y[:-1])*0.5*np.diff(x)[:,None]).sum(0)/(x[-1]-x[0])
        for method in TRAINED[1:]:
            test = wilcoxon_pair(areas["flynav_core"], areas[method])
            comparisons[f"{method}_s{seed}"] = dict(**test, core_mean_auc=float(areas["flynav_core"].mean()),
                                                    comparator_mean_auc=float(areas[method].mean()))
    ordered = sorted(comparisons.values(), key=lambda t: t["p"])
    adjusted = 0.0
    for i, test in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(ordered)-i)*test["p"]))
        test["p_holm"] = adjusted
    curves["paired_sample_efficiency"] = dict(
        metric="Area under validation safe-pass versus environment steps, normalized by training budget. "
               "Two-sided signed-rank over paired cases, with Holm correction across GRUs and seeds. "
               "Mirror layouts are correlated.", tests=comparisons)
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--go2w", type=Path, required=True)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latency", type=Path, help="Serial CPU benchmark on matched pilot layouts")
    parser.add_argument("--transfer-reference", type=Path, help="Previous Table 3 with the frozen adapters' legged transfer results")
    args = parser.parse_args()
    load = lambda path: json.loads(path.read_text(encoding="utf-8"))
    benchmark = load(args.benchmark)
    if benchmark.get("protocol_round", 1) >= 2 and args.latency is None:
        parser.error("Table 1 requires --latency from the serial CPU benchmark")
    main_table, ablations = tables_for_benchmark(benchmark)
    if args.latency:
        serial = load(args.latency)
        main_table["serial_cpu_latency"] = serial
        for method, row in main_table["methods"].items():
            sample = serial["methods"][method]
            row["heldout_pool_mean_decision_ms"] = row["mean_decision_ms"]
            row.update(mean_decision_ms=sample["mean_ms"], p95_decision_ms=sample["p95_ms"], backend=sample["backend"])
        for name, test in (*main_table["paired_by_training_seed"]["101"].items(), *ablations["paired_vs_full"].items()):
            if name in serial["paired_vs_core"]:
                latency = serial["paired_vs_core"][name]
                test["wilcoxon"]["serial_decision_ms"] = latency.get("all_24_layouts", latency)
                if "base_12_mirror_pairs" in latency:
                    test["wilcoxon"]["serial_decision_base12_ms"] = latency["base_12_mirror_pairs"]
        for name, row in ablations["methods"].items():
            key = "flynav_core" if name == "flynav_core_s101" else name
            if key in serial["methods"]:
                sample = serial["methods"][key]
                row["heldout_pool_mean_decision_ms"] = row["mean_decision_ms"]
                row.update(mean_decision_ms=sample["mean_ms"], p95_decision_ms=sample["p95_ms"], backend=sample["backend"])
        main_table["protocol"] = dict(main_table["protocol"], latency=serial["scope"],
            paired_latency_scope=serial["pairing"])
    args.output.mkdir(parents=True, exist_ok=True)
    field = table_for_go2w(load(args.go2w))
    if args.transfer_reference:
        field["legged_transfer"] = load(args.transfer_reference)["legged_transfer"]
    for name, table in (
        ("table1_main", main_table), ("table2_ablations", ablations),
        ("table3_go2w_pure_neural", field),
        ("learning_curves", curves_with_intervals(load(args.curves))),
    ):
        save_json(args.output / f"{name}.json", table)
    for name, row in main_table["methods"].items():
        value = row["safe_pass"]
        print(name, f"{value['count']}/{value['n']}", value["wilson95"], f"{row['mean_decision_ms']:.3f} ms")


if __name__ == "__main__":
    main()
