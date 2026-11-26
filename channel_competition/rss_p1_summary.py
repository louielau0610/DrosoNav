"""Aggregate completed Stage-2 runs using the frozen layout/seed pairing."""

from collections import Counter
from dataclasses import asdict
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
import torch

from channel_competition.paper_benchmark import P1_TRAINED, TRAIN_SEEDS
from channel_competition.paper_proxy import REWARD
from channel_competition.paper_worlds import FAMILIES
from channel_competition.train_e2e import TrainingSchedule
from common.experiment import save_json


ROOT = Path("runs/rss_supplement/p1")
ARCHIVE = Path("runs/paper_v3/heldout100")
REFERENCE_MODELS = Path("channel_competition/models/flynav_core")
GEOMETRIC = ("orca", "c3bf_qp")
FLAGS = ("collision", "timeout", "boundary", "tilt", "fallen")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(rows):
    passed = sum(r["safe_completed"] for r in rows)
    causes = Counter("+".join(k for k in FLAGS if r[k]) or "other" for r in rows if not r["safe_completed"])
    return dict(n=len(rows), passed=passed, pass_rate=passed / len(rows),
                failure_flags={k: sum(r[k] for r in rows) for k in FLAGS}, exclusive_failures=dict(causes),
                mean_min_clearance_m=float(np.mean([r["min_clearance_m"] for r in rows])))


def ordered_runs(episodes, presets, cases):
    """One seed per row, then family, layout and mirror in manifest order."""
    runs = []
    for preset in presets:
        rows = [r for r in episodes if r["preset"] == preset]
        index = {r["case"]: r for r in rows}
        if len(rows) != len(cases) or set(index) != {c["spec"]["name"] for c in cases}:
            raise ValueError(f"Incomplete or duplicate heldout episodes for {preset}")
        run = []
        for c in cases:
            row = index[c["spec"]["name"]]
            if (row["family"], row["layout_pair"], row["physics_seed"], row["intent_seed"], row["pattern"]) != (
                    c["family"], c["pair"], c["seed"], c["intent_seed"], c["spec"]["pattern"]):
                raise ValueError(f"Unpaired episode {preset}/{row['case']}")
            run.append(row)
        runs.append(run)
    return runs


def compare(runs, reference, draws):
    def cluster_means(group, key):
        return np.array([[r[key] for r in run] for run in group], dtype=float).reshape(-1, 5, 10, 2).mean((0, 3))

    gains = 100 * (cluster_means(runs, "safe_completed") - cluster_means(reference, "safe_completed"))
    delta = float(gains.mean())
    boot = gains[np.arange(5)[None, :, None], draws].mean(axis=(1, 2))
    p = (1 + np.count_nonzero(np.abs(boot - delta) >= abs(delta) - 1e-10)) / (len(draws) + 1)
    gap = (cluster_means(runs, "min_clearance_m") - cluster_means(reference, "min_clearance_m")).ravel()
    ranked = gap.round(12)
    test = wilcoxon(ranked, alternative="two-sided", zero_method="wilcox") if ranked.any() else None
    return dict(delta_pp=delta, ci95_pp=np.quantile(boot, [.025, .975]).tolist(), two_sided_p=float(p),
                delta_pp_by_family=dict(zip(FAMILIES, gains.mean(1).tolist())),
                clearance_wilcoxon=dict(n_layouts=len(gap), n_nonzero=int(np.count_nonzero(ranked)),
                                        mean_difference_m=float(gap.mean()), median_difference_m=float(np.median(gap)),
                                        statistic=float(test.statistic) if test else 0., p=float(test.pvalue) if test else 1.))


def checkpoint_record(method, seed):
    root = REFERENCE_MODELS if method == "flynav_core" else ROOT / "trained_models"
    path = root / f"{method}_s{seed}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    t = payload["training"]
    if (payload["round_index"] != 130 or t["environment_steps"] != 2_129_920 or t["optimizer_steps"] != 8320
            or (t["method"], t["seed"]) != (method, seed) or t["schedule"] != asdict(TrainingSchedule())
            or t["reward"] != REWARD or "parent" in t):
        raise ValueError(f"Unmatched final budget or initialization in {path}")
    return dict(path=path.as_posix(), round=payload["round_index"], architecture=payload["architecture"],
                config=payload.get("config"), **t)


def main(partial=False):
    benchmark = ROOT / "heldout100"
    archived = read(ARCHIVE / "benchmark_summary.json")["episodes"]
    episodes = read(benchmark / "benchmark_summary.json")["episodes"]
    manifest, baseline_manifest = read(benchmark / "manifest.json"), read(ARCHIVE / "manifest.json")
    if (manifest["cases"] != baseline_manifest["cases"] or manifest["suite"] != "heldout100"
            or manifest["onnx_backend"] != "openvino"):
        raise ValueError("Stage-2 and frozen evaluation protocols differ")
    cases = sorted(manifest["cases"], key=lambda c: (FAMILIES.index(c["family"]), c["pair"], c["spec"]["name"]))
    for i, family in enumerate(FAMILIES):
        pairs = cases[i*20:(i+1)*20]
        if (len(pairs) != 20 or any(c["family"] != family for c in pairs)
                or len({c["pair"] for c in pairs}) != 10 or any(
                    left["pair"] != right["pair"] or {left["spec"]["mirror"], right["spec"]["mirror"]} != {-1, 1}
                    for left, right in zip(pairs[::2], pairs[1::2]))):
            raise ValueError(f"Expected ten left/right pairs for {family}")
    timing_path = ROOT / "cpu_latency.json"
    latency = read(timing_path) if timing_path.is_file() or not partial else None
    if latency and (latency["workers"] != 1 or latency["affinity"] is None):
        raise ValueError("Expected serial performance-core latency")
    draws = np.random.default_rng(101).integers(0, 10, (10_000, 5, 10))
    def names(method):
        return [f"{method}_s{s}" for s in TRAIN_SEEDS] if method not in GEOMETRIC else [method]

    full = ordered_runs(archived, names("flynav_core"), cases)
    results, comparisons = {}, {}
    completed = {r["preset"] for r in episodes}
    pending, individual_seeds = [], {}
    for method in ("flynav_core", *P1_TRAINED, *GEOMETRIC):
        presets = names(method)
        if partial and method != "flynav_core" and not completed.issuperset(presets):
            pending.extend(k for k in presets if k not in completed)
            for index, key in enumerate(presets):
                if key in completed:
                    run = ordered_runs(episodes, [key], cases)
                    individual_seeds[key] = dict(**describe(run[0]), paired_vs_same_seed=compare(run, full[index:index+1], draws))
            continue
        runs = full if method == "flynav_core" else ordered_runs(episodes, presets, cases)
        rows = [row for run in runs for row in run]
        records = [checkpoint_record(method, s) for s in TRAIN_SEEDS] if method not in GEOMETRIC else []
        seed_latency = {}
        for key in presets if latency else ():
            tag = "flynav_core" if key == "flynav_core_s101" else key
            item = latency["methods"][tag]
            if len(item["episodes"]) != 24:
                raise ValueError(f"Incomplete Pilot24 timing for {key}")
            seed_latency[key] = {k: item[k] for k in ("n", "mean_ms", "p95_ms", "over_100_ms", "over_100_ms_rate", "backend")}
        results[method] = dict(**describe(rows), parameters=rows[0]["params"], checkpoints=records,
                               by_controller={k: describe(run) for k, run in zip(presets, runs)},
                               families={f: describe([r for r in rows if r["family"] == f]) for f in FAMILIES},
                               paired_vs_core=compare(runs, full, draws), pilot24=latency["pooled_decisions"][method] if latency else None,
                               pilot24_by_controller=seed_latency)
        if method in GEOMETRIC:
            bad = sum(r["infeasible_decisions"] for r in rows)
            n = sum(r["decisions"] for r in rows)
            results[method]["heldout_solver"] = dict(infeasible=bad, decisions=n, infeasible_rate=bad/n)
        if method in GEOMETRIC and latency:
            pilot = latency["methods"][method]["episodes"]
            bad, n = sum(r["infeasible_decisions"] for r in pilot), sum(r["decisions"] for r in pilot)
            results[method]["pilot24_solver"] = dict(infeasible=bad, decisions=n, infeasible_rate=bad/n)
        if method == "gru_m2_matched":
            comparisons["gru_m2_minus_gru_matched"] = compare(runs, ordered_runs(archived, names("gru_matched"), cases), draws)
        if method.startswith("flynav_core_retrain_"):
            initial_ablation = method.replace("flynav_core_retrain_", "core_")
            source = (ROOT.parent / "p0/heldout100_ablations/benchmark_summary.json"
                      if initial_ablation == "core_undirected_yield" else ARCHIVE / "benchmark_summary.json")
            frozen_episodes = read(source)["episodes"] if initial_ablation == "core_undirected_yield" else archived
            old = ordered_runs(frozen_episodes, [initial_ablation], cases)
            comparisons[method + "_minus_frozen_ablation_s101"] = dict(
                matched_training_seed=101, frozen_source=source.as_posix(), frozen_ablation=describe(old[0]),
                retrained=describe(runs[0]), **compare(runs[:1], old, draws))
    result = dict(status="in_progress" if pending or latency is None else "complete", pending_heldout=pending,
                  completed_seeds_awaiting_group=individual_seeds,
                  reference=(ARCHIVE / "benchmark_summary.json").as_posix(),
                  benchmark=(benchmark / "benchmark_summary.json").as_posix(), pilot=timing_path.as_posix() if latency else None,
                  bootstrap_seed=101, replicates=len(draws), families=FAMILIES, methods=results, contrasts=comparisons,
                  inference="Method minus frozen core. Average seeds and both mirrors per layout. Resample ten layouts "
                            "per family, keeping all paired measurements. Percentile 95% CI and two-sided null-centered "
                            "bootstrap p with plus-one correction. Clearance Wilcoxon uses all 50 layout differences "
                            "including failures. Unadjusted p values, conditional on the three training seeds.",
                  latency="Complete decision ticks pooled across Pilot24 and the available training seeds. "
                          "P95 and the strict >100 ms fraction are computed from individual timings.")
    staged = ROOT / "p1_summary.pending"
    save_json(staged, result)
    staged.replace(ROOT / "p1_summary.json")
    write_report(result)
    if result["status"] == "complete":
        write_inventory()


def write_report(result):
    table = [
        "# RSS Stage-2 足式 Go2 仿真实验",
        "", "最终第 130 轮，每个学习种子 2,129,920 次转移。通过率差取本方法减冻结 DrosoNav 三种子。",
        "", "| 方法 | 通过 | Δ pp [95% CI] | 重抽 p | 五家族通过率 % | 接触 / 超时 / 越界 | 净空 Wilcoxon p | 单核均值 / P95 ms | >100 ms |",
        "|---|---:|---|---:|---|---|---:|---|---:|",
    ]
    for name, row in result["methods"].items():
        paired, flags, lat = row["paired_vs_core"], row["failure_flags"], row["pilot24"]
        low, high = paired["ci95_pp"]
        rates = " / ".join(f"{100 * row['families'][f]['pass_rate']:.1f}" for f in FAMILIES)
        ms = f"{lat['mean_ms']:.3f} / {lat['p95_ms']:.3f}" if lat else "待测"
        over = f"{100 * lat['over_100_ms_rate']:.3f}%" if lat else "待测"
        table.append(f"| {name} | {row['passed']}/{row['n']} | {paired['delta_pp']:+.2f} [{low:.2f}, {high:.2f}] "
                     f"| {paired['two_sided_p']:.5g} | {rates} | {flags['collision']} / {flags['timeout']} / {flags['boundary']} "
                     f"| {paired['clearance_wilcoxon']['p']:.5g} | {ms} | {over} |")
    table.extend(["", "五家族依次为静态障碍、竞争墙、动态横穿、折返与后追、密集混合。"
                  "在每个家族内重抽 10 对镜像布局，共 10,000 次。区间取百分位，双侧 p 使用零假设中心化与加一修正。"
                  "净空为含失败回合的最小间隙，在 50 个布局内先取镜像及种子均值，再做双侧 Wilcoxon。"])
    if result["status"] == "in_progress":
        table.extend(["", f"实验进行中。还有 {len(result['pending_heldout'])} 个控制器等待完整的 heldout100 记录。"
                      "单核延迟在全部闭环评测结束后测量。"])
        for k, r in result["completed_seeds_awaiting_group"].items():
            table.append(f"\n`{k}` 已通过 {r['passed']}/{r['n']}，相对同种子完整策略差 "
                         f"{r['paired_vs_same_seed']['delta_pp']:+.2f} pp。")
    if "c3bf_qp" in result["methods"]:
        qp = result["methods"]["c3bf_qp"]["heldout_solver"]
        table.extend(["", f"C3BF-QP 在 heldout100 有 {qp['infeasible']:,}/{qp['decisions']:,} 个决策拍不可行"
                      f"（{100 * qp['infeasible_rate']:.2f}%）。"])
    for name, c in result["contrasts"].items():
        lo, hi = c["ci95_pp"]
        table.extend(["", f"`{name}` 的通过率差为 {c['delta_pp']:+.2f} pp，95% CI [{lo:.2f}, {hi:.2f}]，"
                      f"双侧 p = {c['two_sided_p']:.5g}。"])
    (ROOT / "report.md").write_text("\n".join(table) + "\n", encoding="utf-8")


def write_inventory():
    source = ["README.md", "channel_competition/README.md", "tests/test_rss_p1.py"]
    source.extend(f"channel_competition/{module}.py" for module in (
        "bio_simulation", "flynav_core", "gru_navigation", "paper_benchmark", "paper_latency", "train_e2e",
        "modern_baselines", "rss_p1_run", "rss_p1_summary"))
    inventory = ROOT / "files.tsv"
    paths = {path.as_posix() for path in ROOT.rglob("*") if path.is_file()}
    paths.add(inventory.as_posix())
    lines = ["scope\tpath", *(f"source\t{path}" for path in sorted(source)),
             *(f"run\t{path}" for path in sorted(paths))]
    inventory.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Publish only complete method groups and mark outstanding runs")
    main(parser.parse_args().partial)
