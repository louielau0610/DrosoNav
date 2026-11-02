"""Analyze predeclared PFL3 count, timing, perturbation and leaky-input baselines."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import lfilter

from history_q1_run import ROOT, write_csv, write_json
from lif_backend import LIFNetwork

REFERENCE = ROOT / "results/malecns_history_v1/output_feasibility_20261027_01"
CONFIGS = ("O", "W1", "W2", "W3")
WINDOWS = ((100, 300), (800, 1000), (2800, 3000))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def features(window):
    """Window shape: histories x 200 internal ticks x 24 cells."""
    count = window.sum(axis=1).astype(float)
    bins = window.reshape(len(window), 20, 10, 24).sum(axis=2).transpose(0, 2, 1).astype(float)
    timing = (bins - count[:, :, None] / 20).reshape(len(window), -1)
    return count, timing, bins


def fit_probe(path, x, y, train, ledger):
    """Dual ridge with mean squared loss and an unpenalized intercept."""
    if path.exists():
        with np.load(path) as saved:
            return saved["mean"], saved["weight"], float(saved["intercept"])
    mean = x[train].mean(axis=0)
    centered = x[train] - mean
    target_mean = y[train].mean()
    weights = centered.T @ np.linalg.solve(centered @ centered.T + train.sum() * np.eye(train.sum()),
                                          y[train] - target_mean)
    np.savez_compressed(path, mean=mean, weight=weights, intercept=target_mean)
    with ledger.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(event="probe_fitted", probe=path.name)) + "\n")
    return mean, weights, float(target_mean)


def predict(probe, x):
    mean, weights, intercept = probe
    return (x - mean) @ weights + intercept


def accuracy(scores, labels):
    prediction = np.where(scores >= 0, 1, -1)
    return float(np.mean([np.mean(prediction[labels == label] == label) for label in (-1, 1)]))


def manipulated(window, seeds, kind, delta=0):
    """Preserve per-cell counts and event multiplicity; train/test share no branch."""
    result = np.zeros(window.shape, dtype=np.uint8)
    for sample in range(len(window)):
        for cell in range(24):
            times = np.repeat(np.arange(200), window[sample, :, cell].astype(int))
            rng = np.random.default_rng(int(seeds[sample, cell]))
            if kind == "jitter":
                times = times + rng.integers(-delta, delta + 1, size=len(times))
                times = np.where(times < 0, -times - 1, times)
                times = np.where(times >= 200, 399 - times, times)
            elif kind == "full_200ms":
                times = rng.integers(0, 200, size=len(times))
            else:
                times = np.concatenate([rng.integers(k * 50, (k + 1) * 50,
                    size=np.count_nonzero((times >= k * 50) & (times < (k + 1) * 50))) for k in range(4)])
            np.add.at(result[sample, :, cell], times, 1)
    assert np.array_equal(result.sum(axis=1), window.sum(axis=1))
    if kind == "within_50ms":
        assert np.array_equal(result.reshape(len(window), 4, 50, 24).sum(axis=2),
                              window.reshape(len(window), 4, 50, 24).sum(axis=2))
    return result


def distance(a, b, tau):
    """Window-local discrete van Rossum distance, with five-tau zero tail."""
    diff = a.astype(float) - b.astype(float)
    diff = np.pad(diff, ((0, 5 * tau), (0, 0)))
    trace = lfilter([1.0], [1.0, -np.exp(-1.0 / tau)], diff, axis=0)
    return float(np.sqrt(np.sum(trace * trace) / (24 * tau)))


def leaky_baseline(out, records):
    """Six actual EPG input groups, four independent fixed leak times each."""
    mappings = [r for r in read_csv(out / "input_mapping.csv") if r["population"] == "EPG"]
    indices = np.array([int(r["index"]) for r in mappings])
    phase = np.mod(np.array([float(r["phase_rad"]) for r in mappings]), 2 * np.pi)
    groups = np.minimum((phase / (2 * np.pi / 6)).astype(int), 5)
    assert all(np.any(groups == k) for k in range(6))
    with np.load(out / "inputs.npz") as saved:
        cue, delay = saved["cue_current"], saved["delay_current"]
    rheo = (LIFNetwork.V_TH - LIFNetwork.V_REST) * (1 - np.exp(-0.001 / LIFNetwork.TAU_M))
    scale = rheo * (LIFNetwork.EXT_FLOOR + LIFNetwork.EXT_AMP * np.tanh(60 / LIFNetwork.EXT_C))
    decay = np.exp(-1 / np.array([20, 50, 120, 300], dtype=float))
    trajectories = np.empty((48, 3800, 24))
    for n, record in enumerate(records):
        state = np.zeros((6, 4))
        index = int(record["input_index"])
        order = (0, 1) if record["history"] == "plus_minus" else (1, 0)
        stages = []
        for sign in order:
            for _ in range(4):
                stages.extend(cue[index, sign])
        for _ in range(30):
            stages.extend(delay)
        for stage, current in enumerate(stages):
            drive = np.array([current[indices[groups == group]].mean() for group in range(6)]) / scale
            for tick in range(50):
                state = state * decay + drive[:, None] * (1 - decay)
                trajectories[n, stage * 50 + tick] = state.ravel()
    np.savez_compressed(out / "leaky_baseline.npz", state=trajectories, epg_indices=indices,
                        phase_group=groups, tau_ms=np.array([20, 50, 120, 300]), input_scale=scale)
    return trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    status = json.loads((out / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "simulation_complete"
    records = read_csv(out / "reference_O_branches.csv")
    new = read_csv(out / "branches.csv")
    assert len(records) == 48 and len(new) == 144
    labels = np.array([int(r["label"]) for r in records])
    train = np.array([r["split"] == "fit" for r in records])
    test = ~train
    assert train.sum() == test.sum() == 24 and sum(labels[test] == 1) == 12
    with np.load(out / "seed_table.npz") as data:
        seeds = data["seeds"]
    catalog = json.loads((out / "catalog.json").read_text(encoding="utf-8"))
    pfl_columns = np.array(catalog["groups"]["PFL3"])
    spikes = {}
    for config in CONFIGS:
        seq = []
        for record in records:
            path = ((REFERENCE / "traces" / (record["branch_id"] + ".npz")) if config == "O"
                    else (out / "traces" / config / (record["branch_id"] + ".npz")))
            with np.load(path) as data:
                s = data["s"]
                seq.append(s[:, pfl_columns] if config == "O" else s)
        spikes[config] = np.stack(seq)
        assert spikes[config].shape == (48, 3800, 24)
    probe_dir = out / "probes"
    probe_dir.mkdir(exist_ok=True)
    ledger = out / "analysis_ledger.jsonl"
    metrics, predictions, perturbations, surrogate_metrics, pair_rows = [], [], [], [], []
    feature_data = {}
    main_probes = {}

    def evaluate(config, kind, window, mode, scores, fit_id):
        correct = int(np.sum(np.where(scores >= 0, 1, -1) == labels[test]))
        metrics.append(dict(config=config, feature=kind, window=window, mode=mode,
                            correct=correct, n=24, balanced_accuracy=accuracy(scores, labels[test]), fit_id=fit_id))
        for record, label, score in zip(np.asarray(records, dtype=object)[test], labels[test], scores):
            predictions.append(dict(config=config, feature=kind, window=window, mode=mode,
                branch_id=record["branch_id"], pair_id=record["pair_id"], theta_deg=record["theta_deg"],
                amplitude=record["amplitude"], history=record["history"], label=int(label), score=float(score),
                correct=bool((score >= 0) == (label == 1))))

    for config in CONFIGS:
        for widx, (start, end) in enumerate(WINDOWS):
            key = str(end)
            window = spikes[config][:, 800 + start:800 + end, :]
            count, timing, bins = features(window)
            feature_data[f"{config}_{key}_count"] = count
            feature_data[f"{config}_{key}_bins"] = bins.astype(np.uint8)
            feature_data[f"{config}_{key}_timing"] = timing
            for representation, x in (("count", count), ("timing", timing)):
                name = f"main_{config}_{key}_{representation}"
                probe = fit_probe(probe_dir / (name + ".npz"), x, labels, train, ledger)
                main_probes[config, key, representation] = probe
                evaluate(config, representation, key, "own_window", predict(probe, x[test]), name)
                if widx:
                    fixed = main_probes[config, "300", representation]
                    evaluate(config, representation, key, "fixed_300ms", predict(fixed, x[test]),
                             f"main_{config}_300_{representation}")
            for p in range(24):
                left, right = window[2*p], window[2*p+1]
                row = dict(config=config, window=key, pair_id=records[2*p]["pair_id"],
                           split=records[2*p]["split"], theta_deg=records[2*p]["theta_deg"],
                           amplitude=records[2*p]["amplitude"],
                           count_distinct_cells=int(np.count_nonzero(count[2*p] != count[2*p+1])),
                           timing_distinct_cells=int(np.count_nonzero(np.any(left != right, axis=0))),
                           active_cells_plus_minus=int(np.count_nonzero(count[2*p])),
                           active_cells_minus_plus=int(np.count_nonzero(count[2*p+1])),
                           spikes_plus_minus=int(count[2*p].sum()), spikes_minus_plus=int(count[2*p+1].sum()))
                for tau in (1, 10, 50):
                    row[f"distance_tau{tau}_ms"] = distance(left, right, tau)
                pair_rows.append(row)
        primary = spikes[config][:, 900:1100, :]
        probe = main_probes[config, "300", "timing"]
        clean = predict(probe, features(primary)[1][test])
        for kind, delta in enumerate((1, 5, 10)):
            for rep in range(10):
                altered = manipulated(primary[test], seeds[kind, rep, test], "jitter", delta)
                scores = predict(probe, features(altered)[1])
                perturbations.append(dict(config=config, delta_ms=delta, replicate=rep,
                                          balanced_accuracy=accuracy(scores, labels[test])))
                for record, label, score in zip(np.asarray(records, dtype=object)[test], labels[test], scores):
                    predictions.append(dict(config=config, feature="timing", window="300", mode=f"jitter_{delta}_{rep}",
                        branch_id=record["branch_id"], pair_id=record["pair_id"], theta_deg=record["theta_deg"],
                        amplitude=record["amplitude"], history=record["history"], label=int(label), score=float(score),
                        correct=bool((score >= 0) == (label == 1))))
        for mode_index, mode in enumerate(("full_200ms", "within_50ms")):
            for rep in range(10):
                surrogate = manipulated(primary, seeds[3 + mode_index, rep], mode)
                x = features(surrogate)[1]
                name = f"surrogate_{config}_{mode}_{rep:02d}"
                surrogate_probe = fit_probe(probe_dir / (name + ".npz"), x, labels, train, ledger)
                scores = predict(surrogate_probe, x[test])
                surrogate_metrics.append(dict(config=config, mode=mode, replicate=rep,
                                               balanced_accuracy=accuracy(scores, labels[test])))
                for record, label, score in zip(np.asarray(records, dtype=object)[test], labels[test], scores):
                    predictions.append(dict(config=config, feature="timing", window="300", mode=f"{mode}_{rep}",
                        branch_id=record["branch_id"], pair_id=record["pair_id"], theta_deg=record["theta_deg"],
                        amplitude=record["amplitude"], history=record["history"], label=int(label), score=float(score),
                        correct=bool((score >= 0) == (label == 1))))
        print(f"Analyzed {config}: 6 main probes, jitter and 20 time controls.", flush=True)
    np.savez_compressed(out / "features.npz", **feature_data)

    baseline = leaky_baseline(out, records)
    for start, end in WINDOWS:
        key = str(end)
        x = baseline[:, 800 + start:800 + end, :][:, 9::10, :].transpose(0, 2, 1).reshape(48, 480)
        name = f"baseline_{key}"
        probe = fit_probe(probe_dir / (name + ".npz"), x, labels, train, ledger)
        evaluate("leaky", "state", key, "own_window", predict(probe, x[test]), name)
    write_csv(out / "readout_metrics.csv", metrics)
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "jitter_metrics.csv", perturbations)
    write_csv(out / "surrogate_metrics.csv", surrogate_metrics)
    write_csv(out / "pair_metrics.csv", pair_rows)

    robustness = {}
    for config in CONFIGS:
        clean = next(r["balanced_accuracy"] for r in metrics if r["config"] == config and
                     r["feature"] == "timing" and r["window"] == "300" and r["mode"] == "own_window")
        curve = [clean] + [float(np.mean([r["balanced_accuracy"] for r in perturbations
                                         if r["config"] == config and r["delta_ms"] == d])) for d in (1, 5, 10)]
        robustness[config] = dict(curve=curve, S=float(np.mean(curve)))
    summary = dict(robustness=robustness,
        S_O_minus_median_W=robustness["O"]["S"] - float(np.median([robustness[w]["S"] for w in CONFIGS[1:]])),
        bin_differences_vs_O={w: {t: {split: int(np.count_nonzero(
            feature_data[f"O_{t}_bins"][mask] != feature_data[f"{w}_{t}_bins"][mask]))
            for split, mask in (("fit", train), ("holdout", test))}
            for t in ("300", "1000", "3000")} for w in CONFIGS[1:]},
        leaky_test_score_abs={t: {"min": min(abs(r["score"]) for r in predictions
            if r["config"] == "leaky" and r["window"] == t and r["mode"] == "own_window"),
            "max": max(abs(r["score"]) for r in predictions
            if r["config"] == "leaky" and r["window"] == t and r["mode"] == "own_window")}
            for t in ("300", "1000", "3000")},
        clean_metrics=metrics, planned_and_completed_fits=dict(main=24, surrogate=80, baseline=3),
        model_branches_new=144, reused_O=48, new_graphs=0, robot_runs=0,
        statistical_scope="exploratory; three core-internal raw-weight-matched graphs; no formal p value")
    assert len(list(probe_dir.glob("main_*.npz"))) == 24
    assert len(list(probe_dir.glob("surrogate_*.npz"))) == 80
    assert len(list(probe_dir.glob("baseline_*.npz"))) == 3
    write_json(out / "summary.json", summary)
    plot_results(out, metrics, perturbations, surrogate_metrics, spikes, records, summary)
    make_report(out, summary, metrics, surrogate_metrics, pair_rows)
    print(json.dumps({"robustness": robustness, "S_O_minus_median_W": summary["S_O_minus_median_W"],
                      "completed_fits": summary["planned_and_completed_fits"]}, ensure_ascii=False, indent=2))


def plot_results(out, metrics, perturbations, surrogate_metrics, spikes, records, summary):
    fig, ax = plt.subplots(figsize=(7, 4))
    for config in CONFIGS:
        clean = next(r["balanced_accuracy"] for r in metrics if r["config"] == config and r["feature"] == "timing"
                     and r["window"] == "300" and r["mode"] == "own_window")
        points = [clean] + [np.mean([r["balanced_accuracy"] for r in perturbations
                                     if r["config"] == config and r["delta_ms"] == d]) for d in (1, 5, 10)]
        ax.plot([0, 1, 5, 10], points, "o-", label=config)
    ax.axhline(.5, color="gray", ls="--")
    ax.set(xlabel="Observation jitter range (ms)", ylabel="Balanced accuracy", ylim=(0, 1.05),
           title="PFL3 timing readout: fixed clean training")
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(out / "robustness.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, mode in zip(axes, ("own_window", "fixed_300ms")):
        for config in CONFIGS:
            rows = [r for r in metrics if r["config"] == config and r["feature"] == "timing" and r["mode"] == mode]
            ax.plot([int(r["window"]) / 1000 for r in rows], [r["balanced_accuracy"] for r in rows], "o-", label=config)
        if mode == "own_window":
            rows = [r for r in metrics if r["config"] == "leaky"]
            ax.plot([int(r["window"]) / 1000 for r in rows], [r["balanced_accuracy"] for r in rows], "k--", label="leaky")
        ax.axhline(.5, color="gray", ls=":"); ax.grid(alpha=.2)
        ax.set(xlabel="Window end after cue (s)", title=mode, ylim=(0, 1.05))
    axes[0].set_ylabel("Balanced accuracy"); axes[0].legend()
    axes[0].set_title(f"own_window (leaky 3s |score| <= {summary['leaky_test_score_abs']['3000']['max']:.1e})")
    fig.tight_layout()
    fig.savefig(out / "delay_decoding.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    positions = np.arange(4)
    for off, mode, label in ((-.24, "count", "count"), (0, "timing", "timing")):
        values = [next(r["balanced_accuracy"] for r in metrics if r["config"] == c and r["feature"] == mode
                       and r["window"] == "300" and r["mode"] == "own_window") for c in CONFIGS]
        ax.bar(positions + off, values, .22, label=label)
    for off, mode in ((.24, "full_200ms"), (.48, "within_50ms")):
        vals = [[r["balanced_accuracy"] for r in surrogate_metrics if r["config"] == c and r["mode"] == mode] for c in CONFIGS]
        ax.bar(positions + off, [np.mean(v) for v in vals], .22, label=mode)
        for x, values in zip(positions + off, vals):
            ax.plot(np.full(len(values), x), values, ".", color="black", alpha=.4, ms=3)
    ax.axhline(.5, color="gray", ls="--"); ax.set_xticks(positions + .12, CONFIGS)
    ax.set(ylim=(0, 1.05), ylabel="Balanced accuracy", title="Count, timing and count-preserving controls")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "count_timing_controls.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(4, 2, figsize=(13, 10))
    phase_data = {}
    t = np.arange(3800) / 1000 - .799
    for i, config in enumerate(CONFIGS):
        for h in range(2):
            times, cells = np.nonzero(spikes[config][h])
            axes[i, 0].scatter(t[times], cells + h * 24, s=1.5)
        axes[i, 0].axvline(0, color="black", lw=.6); axes[i, 0].set_title(f"{config}: first planned pair")
        per_cell_phase = spikes[config][:, 800:, :].reshape(48, 30, 100, 24).sum(axis=1)
        phase_data[config + "_plus_minus"] = per_cell_phase[0::2].sum(axis=0)
        phase_data[config + "_minus_plus"] = per_cell_phase[1::2].sum(axis=0)
        phase = per_cell_phase.sum(axis=2)
        for h, label in ((0, "+ then -"), (1, "- then +")):
            axes[i, 1].plot(np.arange(100), phase[h::2].mean(axis=0), label=label)
        axes[i, 1].axvline(50, color="gray", ls=":"); axes[i, 1].set_title(f"{config}: mean delay background phase")
        axes[i, 0].set_ylabel("Cell / history"); axes[i, 1].set_ylabel("Spikes per history")
        if i == 0: axes[i, 1].legend(fontsize=8)
    axes[-1, 0].set_xlabel("Seconds after cue"); axes[-1, 1].set_xlabel("Phase within 100 ms cycle (ms)")
    fig.tight_layout(); fig.savefig(out / "patterns_and_phase.png", dpi=160); plt.close(fig)
    np.savez_compressed(out / "phase_counts.npz", **phase_data,
                        description="per condition history total, 100 1ms phases x 24 PFL3 cells")


def make_report(out, summary, metrics, surrogate_metrics, pair_rows):
    lines = ["# PFL3 功能发现：Original 与 CX-W 筛查", "",
             "完成 144 条 W 历史，复用 48 条 O 历史；每图同一协议，各自训练相同预算读出。"
             "本批是探索性筛查，旧条件已参与发现，三张重连图不构成独立统计确认。", "",
             "## 主要时序稳健可读性", "",
             "| 图 | 0 ms BA | ±1 ms BA | ±5 ms BA | ±10 ms BA | S |", "|---|---:|---:|---:|---:|---:|"]
    for config, item in summary["robustness"].items():
        lines.append(f"| {config} | " + " | ".join(f"{x:.4f}" for x in item["curve"] + [item["S"]]) + " |")
    lines += ["", f"S_O − median(S_W) = {summary['S_O_minus_median_W']:.4f}。每个扰动档为 10 次技术扰动的均值，"
              "不是 10 个独立图或独立实验。", "", "## 清洁计数与时间读出", "",
              "| 图 | Count .3s | Timing .3s | Timing 1s | Timing 3s |",
              "|---|---:|---:|---:|---:|"]
    for config in CONFIGS:
        vals = [next(r["balanced_accuracy"] for r in metrics if r["config"] == config and
                     r["feature"] == feature and r["window"] == window and r["mode"] == "own_window")
                for feature, window in (("count", "300"), ("timing", "300"), ("timing", "1000"), ("timing", "3000"))]
        lines.append(f"| {config} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    base = [r for r in metrics if r["config"] == "leaky"]
    lines += ["", "普通漏积分器各窗口 BA（.3/1/3 s）：" + "、".join(f"{r['balanced_accuracy']:.4f}" for r in base) + "。", "",
              "普通漏积分器在清洁、无噪声条件下的测试绝对分数范围：" + "；".join(
                  f"{int(t)/1000:g} s 为 {summary['leaky_test_score_abs'][t]['min']:.3g}–{summary['leaky_test_score_abs'][t]['max']:.3g}"
                  for t in ("300", "1000", "3000")) + "。3 s 的分数接近零，24/24 只反映确定性无噪声条件下的符号可读性，不能称为稳健的 3 s 保持；本批没有对该基线做扰动。", "",
              "主要窗口留出样本的 10 ms 箱模式，O 与三张 W 逐项相同；拟合集的箱计数条目分别有 " +
              "、".join(str(summary['bin_differences_vs_O'][w]['300']['fit']) for w in ("W1", "W2", "W3")) +
              " 处不同。因此主要曲线重合不是说全时段原始 1 ms 轨迹完全相同。", "",
              "## 同维时序代理", "", "| 图 | 全 200 ms 打乱 BA 均值 | 50 ms 内打乱 BA 均值 |", "|---|---:|---:|"]
    for config in CONFIGS:
        vals = [np.mean([r["balanced_accuracy"] for r in surrogate_metrics if r["config"] == config and r["mode"] == mode])
                for mode in ("full_200ms", "within_50ms")]
        lines.append(f"| {config} | {vals[0]:.4f} | {vals[1]:.4f} |")
    lines += ["", "计数保持代理在拟合集和测试集均重建并各自拟合；代理事件按 1 ms 网格独立有放回抽取，允许重合并保存重数，不作为真实神经元不应期模型。观测 jitter 只施加于测试集。代理均值不能代替独立样本推断。", "",
              "## 证据边界", "", "W 图仅重连 CX 核心内部，C→PFL3 边保持；来源有效出强度未完全保持。"
              "PFL3 固定背景由 Original 接口确定，时序差可能与该周期驱动相关；本批没有定位因果机制。"
              "当前 AB/BA 末项不同，不能将表现直接称为复杂顺序整合。", "",
              "## 工件", "", "- [观测误差曲线](robustness.png)、[延迟与跨时间读出](delay_decoding.png)",
              "- [计数与时序代理](count_timing_controls.png)、[栅格与背景相位](patterns_and_phase.png)",
              "- readout_metrics.csv、predictions.csv、jitter_metrics.csv、surrogate_metrics.csv、pair_metrics.csv：逐条件与图级结果。",
              "- features.npz、phase_counts.npz、leaky_baseline.npz、probes/、seed_table.npz：表示、逐细胞周期相位、基线、读出与预定随机种子。",
              "- traces/、protocol.json、validation.json、execution.md、source/：新增脉冲轨迹及实际执行依据。", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
