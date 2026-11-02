"""Fixed-budget same/different readouts, additive controls, and window interactions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from history_q1_run import write_csv, write_json
from lif_backend import LIFNetwork
from pfl3_discovery_analyze import read_csv, fit_probe, predict, accuracy, manipulated

CONFIGS = ("O", "W1", "W2", "W3")
WINDOWS = ((100, 300), (800, 1000))


def build_baseline(out, records):
    """Integrate actual EPG input only; Q will be a fixed observation of L."""
    rows = [r for r in read_csv(out / "input_mapping.csv") if r["population"] == "EPG"]
    indices = np.array([int(r["index"]) for r in rows])
    phase = np.mod([float(r["phase_rad"]) for r in rows], 2 * np.pi)
    groups = np.minimum((phase / (2 * np.pi / 6)).astype(int), 5)
    assert all(np.any(groups == k) for k in range(6))
    with np.load(out / "inputs.npz") as data:
        cues, common, background = data["cue_current"], data["X_current"], data["delay_current"]
    rheo = (LIFNetwork.V_TH - LIFNetwork.V_REST) * (1 - np.exp(-.001 / LIFNetwork.TAU_M))
    scale = rheo * (LIFNetwork.EXT_FLOOR + LIFNetwork.EXT_AMP * np.tanh(60 / LIFNetwork.EXT_C))
    tau = np.array([20, 50, 120, 300])
    decay = np.exp(-1.0 / tau)
    linear = np.empty((96, 2000, 24), dtype=np.float64)
    for n, record in enumerate(records):
        index = int(record["input_index"])
        stages = []
        for position in ("cue1", "cue2"):
            for _ in range(4):
                stages.extend(cues[index, int(record[position])])
        for _ in range(2):
            stages.extend(common)
        for _ in range(10):
            stages.extend(background)
        state = np.zeros((6, 4))
        for stage, current in enumerate(stages):
            drive = np.array([current[indices[groups == k]].mean() for k in range(6)]) / scale
            for tick in range(50):
                state = state * decay + drive[:, None] * (1 - decay)
                linear[n, stage * 50 + tick] = state.ravel()
    np.savez_compressed(out / "baseline_L.npz", state=linear, epg_indices=indices,
                        phase_groups=groups, tau_ms=tau, input_scale=scale)
    return linear


def spike_features(window):
    count = window.sum(axis=1).astype(np.float64)
    bins = window.reshape(len(window), 20, 10, 24).sum(axis=2).transpose(0, 2, 1)
    return bins.reshape(len(window), 480).astype(np.float64), count


def measure(scores, labels, records, train_mean):
    prediction = np.where(scores >= 0, 1, -1)
    correct = prediction == labels
    cue2 = np.array([int(r["cue2"]) for r in records])
    assert len(scores) == 48 and len(scores) % 4 == 0
    return dict(G=float(1 - np.sum((labels - scores) ** 2) / np.sum((labels - train_mean) ** 2)),
        BA=accuracy(scores, labels), correct=int(correct.sum()), n=48,
        recall_same=float(correct[labels == 1].mean()), recall_different=float(correct[labels == -1].mean()),
        BA_cue2_A=accuracy(scores[cue2 == 0], labels[cue2 == 0]),
        BA_cue2_B=accuracy(scores[cue2 == 1], labels[cue2 == 1]),
        quartets_all_correct=int(np.all(correct.reshape(-1, 4), axis=1).sum()), quartets=12,
        mean_signed_score=float(np.mean(labels * scores)), min_signed_score=float(np.min(labels * scores)),
        min_abs_score=float(np.min(np.abs(scores))), max_abs_score=float(np.max(np.abs(scores))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    assert json.loads((out / "run_status.json").read_text())["status"] == "simulation_complete"
    records = read_csv(out / "conditions.csv")
    labels = np.array([int(r["label"]) for r in records])
    train = np.array([r["split"] == "fit" for r in records])
    test = ~train
    assert train.sum() == test.sum() == 48 and labels[train].sum() == labels[test].sum() == 0
    test_records = [r for r, selected in zip(records, test) if selected]
    assert all([r["sequence"] for r in test_records[k:k+4]] == ["AAX", "ABX", "BAX", "BBX"] for k in range(0, 48, 4))
    catalog = json.loads((out / "catalog.json").read_text())
    with np.load(out / "seed_table.npz") as data:
        seeds = data["seeds"]
    probe_dir = out / "probes"
    probe_dir.mkdir(exist_ok=True)
    ledger = out / "analysis_ledger.jsonl"
    metrics, predictions, jitter_rows, interactions = [], [], [], []
    feature_data, interaction_vectors = {}, {}

    def evaluate(config, representation, end, mode, scores, save_metric=True):
        row = dict(config=config, representation=representation, window_ms=end, mode=mode,
                   **measure(scores, labels[test], test_records, labels[train].mean()))
        if save_metric:
            metrics.append(row)
        for record, score, target in zip(test_records, scores, labels[test]):
            predictions.append(dict(config=config, representation=representation, window_ms=end, mode=mode,
                branch_id=record["branch_id"], quartet_id=record["quartet_id"],
                theta_deg=record["theta_deg"], amplitude=record["amplitude"], sequence=record["sequence"],
                cue2=record["cue2"], label=int(target), score=float(score),
                correct=bool((score >= 0) == (target == 1))))
        return row

    def interaction_rows(config, representation, end, values):
        contrast = values[0::4] + values[3::4] - values[1::4] - values[2::4]
        interaction_vectors[f"{config}_{representation}_{end}"] = contrast
        for i, vector in enumerate(contrast):
            rec = records[4*i]
            interactions.append(dict(config=config, representation=representation, anchor_ms=end,
                quartet_id=rec["quartet_id"], split=rec["split"], theta_deg=rec["theta_deg"],
                amplitude=rec["amplitude"], rms=float(np.sqrt(np.mean(vector ** 2))),
                max_abs=float(np.max(np.abs(vector)))))

    for config in CONFIGS:
        traces, auxiliary = [], []
        for record in records:
            with np.load(out / "traces" / config / (record["branch_id"] + ".npz")) as data:
                traces.append(data["s"])
                auxiliary.append(data["auxiliary"])
        spikes, states = np.stack(traces), np.stack(auxiliary)
        assert spikes.shape == (96, 2000, 24)
        fixed_primary = None
        for start, end in WINDOWS:
            window = spikes[:, 1000 + start:1000 + end, :]
            bins, count = spike_features(window)
            for representation, x in (("bins", bins), ("count", count)):
                feature_data[f"{config}_{representation}_{end}"] = x
                name = f"{config}_{representation}_{end}"
                probe = fit_probe(probe_dir / (name + ".npz"), x, labels, train, ledger)
                evaluate(config, representation, end, "own_window", predict(probe, x[test]))
                interaction_rows(config, representation, end, x)
                if representation == "bins":
                    if end == 300:
                        fixed_primary = probe
                    else:
                        evaluate(config, "bins", end, "fixed_300ms", predict(fixed_primary, x[test]))
        primary = spikes[:, 1100:1300, :]
        for kind, delta in enumerate((1, 5, 10)):
            for rep in range(10):
                changed = manipulated(primary[test], seeds[kind, rep, test], "jitter", delta)
                scores = predict(fixed_primary, spike_features(changed)[0])
                row = evaluate(config, "bins", 300, f"jitter_{delta}_{rep}", scores, save_metric=False)
                jitter_rows.append(dict(config=config, delta_ms=delta, replicate=rep,
                                       **{k: row[k] for k in ("G", "BA", "quartets_all_correct")}))
        contrast = states[0::4] + states[3::4] - states[1::4] - states[2::4]
        for aidx, anchor in enumerate(catalog["auxiliary_anchor_ms"]):
            for group, indices in catalog["auxiliary_groups"].items():
                for channel, name in enumerate(catalog["auxiliary_channels"]):
                    vectors = contrast[:, aidx, indices, channel]
                    key = f"{config}_{group}_{name}_{anchor}"
                    interaction_vectors[key] = vectors
                    for i, vector in enumerate(vectors):
                        rec = records[4*i]
                        interactions.append(dict(config=config, representation=group + "_" + name,
                            anchor_ms=anchor, quartet_id=rec["quartet_id"], split=rec["split"],
                            theta_deg=rec["theta_deg"], amplitude=rec["amplitude"],
                            rms=float(np.sqrt(np.mean(vector ** 2))), max_abs=float(np.max(np.abs(vector)))))
        print(f"Analyzed {config}: four readouts plus fixed-readout observation jitter.", flush=True)
    with np.load(out / "baseline_L.npz") as data:
        linear = data["state"]
    for config in ("L", "Q"):
        for start, end in WINDOWS:
            samples = linear[:, 1000 + start:1000 + end, :][:, 9::10, :]
            if config == "Q":
                samples = samples ** 2
            x = samples.transpose(0, 2, 1).reshape(96, 480)
            feature_data[f"{config}_state_{end}"] = x
            probe = fit_probe(probe_dir / f"{config}_state_{end}.npz", x, labels, train, ledger)
            evaluate(config, "state", end, "own_window", predict(probe, x[test]))
            interaction_rows(config, "state", end, x)
    assert len(list(probe_dir.glob("*.npz"))) == 20
    np.savez_compressed(out / "features.npz", **feature_data)
    np.savez_compressed(out / "interaction_vectors.npz", **interaction_vectors)
    write_csv(out / "readout_metrics.csv", metrics)
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "jitter_metrics.csv", jitter_rows)
    write_csv(out / "interactions.csv", interactions)
    primary_metrics = {r["config"]: r for r in metrics if r["window_ms"] == 300 and
                       r["mode"] == "own_window" and r["representation"] in ("bins", "state")}
    summary = dict(primary=primary_metrics,
        G_O_minus_median_W=primary_metrics["O"]["G"] - float(np.median([primary_metrics[c]["G"] for c in CONFIGS[1:]])),
        new_histories=384, new_graphs=0, robot_runs=0, completed_fits=dict(network=16, baseline=4),
        primary_definition="G on unscaled raw 10ms PFL3 bin counts, (.1,.3]s after common X",
        scope="exploratory four-condition groups; three core-internal nulls; no formal significance")
    write_json(out / "summary.json", summary)
    plots(out, metrics, jitter_rows, predictions)
    report(out, summary, metrics, jitter_rows)
    status = json.loads((out / "run_status.json").read_text())
    status.update(analysis_status="completed", completed_fits=20)
    write_json(out / "run_status.json", status)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def plots(out, metrics, jitter_rows, predictions):
    order = (*CONFIGS, "L", "Q")
    def select(c, end=300):
        return next(r for r in metrics if r["config"] == c and r["window_ms"] == end and
                    r["mode"] == "own_window" and r["representation"] in ("bins", "state"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "gray", "tab:purple"]
    axes[0, 0].bar(order, [select(c)["G"] for c in order], color=colors)
    axes[0, 0].axhline(0, color="black", lw=.7)
    axes[0, 0].set(title="Primary: improvement over constant prediction", ylabel="G (negative allowed)")
    axes[0, 1].bar(order, [select(c)["BA"] for c in order], color=colors)
    axes[0, 1].axhline(.5, color="gray", ls="--")
    axes[0, 1].set(title="Clean common-X test", ylabel="Balanced accuracy", ylim=(0, 1.05))
    for c in CONFIGS:
        ys = [select(c)["G"]] + [np.mean([r["G"] for r in jitter_rows if r["config"] == c and r["delta_ms"] == d]) for d in (1, 5, 10)]
        axes[1, 0].plot([0, 1, 5, 10], ys, "o-", label=c)
    axes[1, 0].set(title="Fixed readout; observation jitter only", xlabel="Jitter range (ms)", ylabel="Mean G")
    axes[1, 0].legend(fontsize=8)
    for c in order:
        axes[1, 1].plot([.3, 1.0], [select(c, e)["G"] for e in (300, 1000)], "o-", label=c)
    axes[1, 1].set(title="Equal 200ms windows, each with own readout", xlabel="Window end after X (s)", ylabel="G")
    axes[1, 1].legend(fontsize=8, ncol=2)
    for ax in axes.ravel(): ax.grid(axis="y", alpha=.15)
    fig.tight_layout(); fig.savefig(out / "primary_comparison.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 9))
    for ax, c in zip(axes.ravel(), order):
        rows = [r for r in predictions if r["config"] == c and r["window_ms"] == 300 and
                r["mode"] == "own_window" and r["representation"] in ("bins", "state")]
        array = np.array([r["correct"] for r in rows]).reshape(12, 4)
        ax.imshow(array, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(4), ["AAX", "ABX", "BAX", "BBX"])
        ax.set_yticks(range(12), [f"{r['theta_deg']}deg A={r['amplitude']}" for r in rows[::4]], fontsize=8)
        ax.set_title(f"{c}: {select(c)['quartets_all_correct']}/12 complete quartets")
        for i in range(12):
            for j in range(4):
                ax.text(j, i, "OK" if array[i, j] else "X", ha="center", va="center", fontsize=8)
    fig.suptitle("Held-out four-condition groups; green=correct, red=wrong")
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(out / "quartet_conditions.png", dpi=160); plt.close(fig)


def report(out, summary, metrics, jitter_rows):
    lines = ["# 共同末项 Same/Different 筛查", "",
        "384 条新网络历史及 4 次预运行完成。AAX/ABX/BAX/BBX 各组平衡，X 和延迟输入共同；只训练预定 20 个线性读出。", "",
        "主要指标 G 为相对训练标签均值的测试平方误差改进；零是常数预测水平，负值原样保留。原始 PFL3 10 ms 箱表示不去掉计数分量。", "",
        "## 主要窗口 (.1,.3] s", "", "| 系统 | G | BA | 正确/48 | 完整四条件组/12 | Same召回 | Different召回 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for c, r in summary["primary"].items():
        lines.append(f"| {c} | {r['G']:.8g} | {r['BA']:.4f} | {r['correct']} | {r['quartets_all_correct']} | {r['recall_same']:.4f} | {r['recall_different']:.4f} |")
    lines += ["", f"G_O − median(G_W) = {summary['G_O_minus_median_W']:.8g}。三张 W 仅作核心内部结构筛查，不作正式显著性检验。", "",
              "## 分数幅度", "", "| 系统 | 最小绝对分数 | 最大绝对分数 | 最小有符号分数 |", "|---|---:|---:|---:|"]
    for c, r in summary["primary"].items():
        lines.append(f"| {c} | {r['min_abs_score']:.6g} | {r['max_abs_score']:.6g} | {r['min_signed_score']:.6g} |")
    lines += ["", "L 是实际外部输入驱动的 24 状态线性漏积分器，Q 是相同状态的固定逐元素平方观察；两者均不读取标签缓存，均用与网络相同预算的线性读出。Q 不是通用非线性最优基线。", "",
              "## 次要窗口及计数对照", "", "| 系统 | 表示 | 窗口结束ms | 读取方式 | G | BA | 完整组/12 |", "|---|---|---:|---|---:|---:|---:|"]
    for r in metrics:
        if r["window_ms"] != 300 or r["representation"] == "count":
            lines.append(f"| {r['config']} | {r['representation']} | {r['window_ms']} | {r['mode']} | {r['G']:.8g} | {r['BA']:.4f} | {r['quartets_all_correct']} |")
    lines += ["", "## 解释边界", "",
        "本任务检验双项相同／不同，不检验 AB 与 BA 的顺序区分。四序列总体平衡不等于逐试次累计输入相同，简单非线性动力学也可能解决。",
        "W 保留 C→PFL3 边，来源有效出强度未完全保持，部分内部块几乎未动。结论只针对现有子图、冻结动力学、输入接口及三张零模型。",
        "观测 jitter 为辅助结果，不是网络动力学抗噪声；技术副本不增加独立实验数。辅助群体交互不被事后提升为主要读出。", "",
        "## 工件", "", "- [图级比较](primary_comparison.png)、[逐条件与基线](quartet_conditions.png)",
        "- readout_metrics.csv、predictions.csv：G、召回、cue2 分层、四条件组、分数与逐条件预测。",
        "- interactions.csv、interaction_vectors.npz：原始双项交互，含辅助 E/H/PFL3 状态，不是额外分类器。",
        "- features.npz、baseline_L.npz、probes/、seed_table.npz、jitter_metrics.csv：表示、基线及预定辅助分析。",
        "- protocol.json、catalog.json、inputs.npz、validation.json、execution.md、traces/、source/：协议与执行依据。", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
