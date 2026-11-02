"""Describe frozen state and spike differences; never fit a readout or select conditions."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from history_q1_run import write_csv, write_json


def load_trace(path):
    with np.load(path) as saved:
        return {k: saved[k] for k in ("v", "I", "a", "s")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    protocol = json.loads((out / "protocol.json").read_text())
    catalog = json.loads((out / "catalog.json").read_text())
    status = json.loads((out / "run_status.json").read_text())
    assert status["status"] == "completed"
    with (out / "branches.csv").open() as stream:
        records = list(csv.DictReader(stream))
    with (out / "nodes.csv").open() as stream:
        nodes = list(csv.DictReader(stream))
    assert len(records) == 48
    groups = {k: np.array(v, dtype=int) for k, v in catalog["groups"].items()}
    observed = np.array(catalog["indices"])
    left = np.flatnonzero(np.isin(observed, catalog["dna02_left"]))
    right = np.flatnonzero(np.isin(observed, catalog["dna02_right"]))
    ticks = np.arange(1, 3801)
    delay_ms = ticks - 800
    windows = [("cue1", -800, -400), ("cue2", -400, 0),
               ("delay_0_0.1", 0, 100), ("primary_0.1_0.3", 100, 300),
               ("delay_0.3_1", 300, 1000), ("delay_1_3", 1000, 3000)]
    group_sums = {k: dict(rms=np.zeros((3800, 3)), spikes=np.zeros((2, 380))) for k in groups}
    state_rows, count_rows, pair_rows = [], [], []
    primary_matrix, differential_matrix, pair_labels = [], [], []
    first_traces = None
    for pair_number in range(24):
        pair_records = records[2 * pair_number:2 * pair_number + 2]
        assert [r["history"] for r in pair_records] == ["plus_minus", "minus_plus"]
        assert pair_records[0]["pair_id"] == pair_records[1]["pair_id"]
        pair = [load_trace(out / "traces" / (r["branch_id"] + ".npz")) for r in pair_records]
        if pair_number == 0:
            first_traces = [p["s"][:, np.concatenate((left, right))].copy() for p in pair]
        meta = {k: pair_records[0][k] for k in ("pair_id", "split", "theta_deg", "amplitude")}
        pair_labels.append(f"{meta['pair_id']} {meta['theta_deg']}deg A={meta['amplitude']}")
        for group, cols in groups.items():
            for channel_index, channel in enumerate(("v", "I", "a")):
                difference = pair[0][channel][:, cols] - pair[1][channel][:, cols]
                rms = np.sqrt(np.mean(difference ** 2, axis=1))
                group_sums[group]["rms"][:, channel_index] += rms
                for anchor in protocol["state_anchors_s"]:
                    index = 799 + round(anchor * 1000)
                    state_rows.append(dict(**meta, group=group, channel=channel, delay_s=anchor,
                        rms=float(rms[index]), max_abs=float(np.max(np.abs(difference[index]))),
                        exactly_different_cells=int(np.count_nonzero(difference[index]))))
            for history_index, trace in enumerate(pair):
                binned = trace["s"][:, cols].sum(axis=1).reshape(380, 10).sum(axis=1)
                group_sums[group]["spikes"][history_index] += binned / (0.01 * len(cols))
        for record, trace in zip(pair_records, pair):
            for window, start, end in windows:
                counts = trace["s"][(delay_ms > start) & (delay_ms <= end)].sum(axis=0)
                for node, count in zip(nodes, counts):
                    count_rows.append(dict(branch_id=record["branch_id"], **meta,
                        history=record["history"], window=window, group=node["group"],
                        index=node["index"], type=node["type"], side=node["side"], count=int(count)))
        for window, start, end in windows:
            mask = (delay_ms > start) & (delay_ms <= end)
            counts = [p["s"][mask].sum(axis=0) for p in pair]
            nl = [int(c[left].sum()) for c in counts]
            nr = [int(c[right].sum()) for c in counts]
            dn = [nr[i] - nl[i] for i in (0, 1)]
            row = dict(**meta, window=window,
                left_plus_minus=nl[0], right_plus_minus=nr[0],
                left_minus_plus=nl[1], right_minus_plus=nr[1],
                dN_plus_minus=dn[0], dN_minus_plus=dn[1], delta_dN=dn[0] - dn[1],
                D_count_vector_distinct=bool(np.any(counts[0][groups["D"]] != counts[1][groups["D"]])),
                D_spike_timing_distinct=bool(np.any(pair[0]["s"][mask][:, groups["D"]] !=
                                                  pair[1]["s"][mask][:, groups["D"]])))
            for group in ("E", "H", "PFL2", "PFL3", "D"):
                row[group + "_plus_minus"] = int(counts[0][groups[group]].sum())
                row[group + "_minus_plus"] = int(counts[1][groups[group]].sum())
                row[group + "_count_distinct"] = bool(np.any(counts[0][groups[group]] != counts[1][groups[group]]))
                row[group + "_timing_distinct"] = bool(np.any(
                    pair[0]["s"][mask][:, groups[group]] != pair[1]["s"][mask][:, groups[group]]))
            pair_rows.append(row)
            if window == "primary_0.1_0.3":
                primary_matrix.append([nl[0], nr[0], nl[1], nr[1]])
                differential_matrix.append([dn[0], dn[1], dn[0] - dn[1]])
        print(f"Analyzed {meta['pair_id']}: {meta['theta_deg']}deg A={meta['amplitude']}", flush=True)
    write_csv(out / "state_pair_differences.csv", state_rows)
    write_csv(out / "cell_spike_counts.csv", count_rows)
    write_csv(out / "pair_output_metrics.csv", pair_rows)

    time_s = delay_ms / 1000
    bin_s = np.arange(380) * 0.01 - 0.8 + 0.005
    fig, axes = plt.subplots(5, 4, figsize=(16, 12), sharex=True)
    for row_index, (group, values) in enumerate(group_sums.items()):
        for channel_index, channel in enumerate(("v", "I", "a")):
            ax = axes[row_index, channel_index]
            ax.plot(time_s, values["rms"][:, channel_index] / 24, lw=1)
            ax.set_title(f"{group}: {channel} paired RMS", fontsize=9)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax = axes[row_index, 3]
        for history_index, label in enumerate(("+theta -> -theta", "-theta -> +theta")):
            ax.plot(bin_s, values["spikes"][history_index] / 24, label=label, lw=1, alpha=0.8)
        ax.set_title(f"{group}: native spikes (Hz/cell)", fontsize=9)
        if row_index == 0:
            ax.legend(fontsize=7)
        for ax in axes[row_index]:
            ax.axvline(-0.4, color="gray", lw=0.6, ls=":")
            ax.axvline(0, color="black", lw=0.7)
            ax.axvspan(0.1, 0.3, color="green", alpha=0.12)
            ax.grid(alpha=0.15)
    for ax in axes[-1]:
        ax.set_xlabel("Model seconds after cue removal")
    fig.suptitle("Original only: mean across all 24 history pairs; 1 ms observations", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "state_and_spikes.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 9), gridspec_kw={"width_ratios": [1.1, 1, 1.4]})
    for ax, matrix, names, title in (
        (axes[0], np.array(primary_matrix), ["L +,-", "R +,-", "L -,+", "R -,+"], "DNa02 counts: (0.1, 0.3] s"),
        (axes[1], np.array(differential_matrix), ["dN +,-", "dN -,+", "Delta dN"], "Right minus left; no fitted mapping")):
        bound = max(1, int(np.max(np.abs(matrix))))
        ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-bound, vmax=bound)
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
        ax.set_yticks(range(24), pair_labels if ax is axes[0] else [""] * 24, fontsize=8)
        for i in range(24):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7)
        ax.set_title(title, fontsize=10)
    raster = axes[2]
    for history_index, trace in enumerate(first_traces):
        for side_index in range(2):
            times = time_s[trace[:, side_index] > 0]
            raster.plot(times, np.full(len(times), history_index * 2 + side_index), "|", ms=12)
    raster.set_yticks(range(4), ["+,- Left", "+,- Right", "-,+ Left", "-,+ Right"])
    raster.set_ylim(-0.6, 3.6)
    raster.set_xlim(-0.8, 3)
    raster.axvline(0, color="black", lw=0.7)
    raster.axvspan(0.1, 0.3, color="green", alpha=0.12)
    raster.set_xlabel("Model seconds after cue removal")
    raster.set_title("First planned pair DNa02 raster\n(empty rows mean no spikes)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "dna02_pair_outputs.png", dpi=160)
    plt.close(fig)

    primary = [r for r in pair_rows if r["window"] == "primary_0.1_0.3"]
    delay_rows = [r for r in pair_rows if r["window"] not in ("cue1", "cue2")]
    total = {g: sum(r[g + "_plus_minus"] + r[g + "_minus_plus"] for r in delay_rows) for g in groups}
    cue_total = {g: sum(r[g + "_plus_minus"] + r[g + "_minus_plus"] for r in pair_rows
                        if r["window"] in ("cue1", "cue2")) for g in groups}
    distinct = {g: sum(r[g + "_count_distinct"] for r in primary) for g in groups}
    timing_distinct = {g: sum(r[g + "_timing_distinct"] for r in primary) for g in groups}
    delay_timing_distinct = {g: sum(any(r[g + "_timing_distinct"] for r in delay_rows
        if r["pair_id"] == f"P{p + 1:02d}") for p in range(24)) for g in groups}
    dn_values = [r["delta_dN"] for r in primary]
    if total["D"] == 0:
        decision = "not_passed_no_native_DNa02_delay_spikes"
        conclusion = "本轮未通过原生输出门槛：全部 48 条历史的完整 3 s 延迟内，左右 DNa02 均无脉冲。"
        next_step = "结束当前冻结版本、当前方向输入下的候选输出诊断；不进入功能优势比较或机器人验证。"
    elif not any(r["D_spike_timing_distinct"] for r in delay_rows):
        decision = "not_passed_DNa02_spikes_not_history_dependent"
        conclusion = "DNa02 存在延迟脉冲，但成对完整时序没有历史差异；未通过历史相关输出门槛。"
        next_step = "记录当前版本的输出限制，停止本轮；不以共同活动启动功能优势比较。"
    else:
        decision = "native_spike_phenomenon_requires_conditionwise_interpretation"
        conclusion = "存在历史相关 DNa02 脉冲；是否形成跨条件稳定、可解释的左右输出须结合全部配对判断。"
        next_step = "先解释配对效应及 PFL 一致性，再决定 Phase 1 资格；不自动进入下一批。"
    summary = dict(decision=decision, conclusion=conclusion, next_step=next_step,
        pairs=24, histories=48, delay_spikes_total=total, cue_spikes_total=cue_total,
        primary_cell_count_distinct_pairs=distinct,
        primary_cell_timing_distinct_pairs=timing_distinct,
        delay_cell_timing_distinct_pairs=delay_timing_distinct,
        primary_D_timing_distinct_pairs=sum(r["D_spike_timing_distinct"] for r in primary),
        primary_delta_dN_positive_pairs=sum(v > 0 for v in dn_values),
        primary_delta_dN_negative_pairs=sum(v < 0 for v in dn_values),
        primary_delta_dN_zero_pairs=sum(v == 0 for v in dn_values),
        new_probe_fits=0, rewires=0, robot_runs=0)
    write_json(out / "summary.json", summary)
    lines = ["# Original 原生输出诊断报告", "", "状态：48 条历史全部完成；无新拟合、重连或机器人运行。", "",
             conclusion, "", "## 冻结设置与有效性", "",
             "沿用 Q2-CX 的 Original、LIF/CSR/C++、gain=20、norm_k=2 和无背景噪声。24 对方向历史的输入向量、转换电流及延迟背景与旧保存输入逐项相同。",
             "一次 2 s 预运行，48 条 0.8 s 提示及 3 s 延迟；记录 186 个观察细胞的每个内部 1 ms 状态与脉冲。",
             "记录器用一条 0.1 s 短序列与旧内核比较，九个动态状态逐项完全一致；记录脉冲与 rho 内部递推一致。校验两条计算路径与研究分支分别计数，见 execution.md。", "",
             "## 原生脉冲结果", "",
             "脉冲总数为所有 48 条历史累计，不能当作独立重复数。主要窗口为提示撤去后的 (0.1,0.3] s。", "",
             "| 观察组 | 提示期脉冲总数 | 3 s 延迟脉冲总数 | 主要窗口计数不同的配对 /24 | 主要窗口时序不同的配对 /24 | 全延迟时序不同的配对 /24 |",
             "|---|---:|---:|---:|---:|---:|"]
    for g in groups:
        lines.append(f"| {g} | {cue_total[g]} | {total[g]} | {distinct[g]} | {timing_distinct[g]} | {delay_timing_distinct[g]} |")
    lines += ["", f"主要窗口 Delta_dN：正 {sum(v > 0 for v in dn_values)} 对、负 {sum(v < 0 for v in dn_values)} 对、零 {sum(v == 0 for v in dn_values)} 对。",
              f"主要窗口 DNa02 逐步脉冲时序不同：{summary['primary_D_timing_distinct_pairs']}/24 对。", "",
              f"PFL3 主要窗口的逐细胞脉冲计数不同为 {distinct['PFL3']}/24 对，完整逐步时序不同为 {timing_distinct['PFL3']}/24 对。计数相同不能解释为脉冲没有历史信息；时序差异也不能替代缺失的 DN 脉冲输出。", "",
              "## 0.3 s 原始状态配对差", "",
              "下表为每个通道、各配对逐细胞 RMS 的最大值。它描述尾迹幅度，不是可用性阈值或解码成绩。", "",
              "| 观察组 | v RMS 最大值 | I RMS 最大值 | a RMS 最大值 |", "|---|---:|---:|---:|"]
    for g in groups:
        maxima = [max(r["rms"] for r in state_rows if r["group"] == g and r["channel"] == c and r["delay_s"] == 0.3)
                  for c in ("v", "I", "a")]
        lines.append(f"| {g} | " + " | ".join(f"{v:.6g}" for v in maxima) + " |")
    lines += ["", "## 判断边界与下一步", "", next_step, "",
              "该结果约束当前子图、输入和冻结动力学。直接 EPG 输入绕过了生物感觉前级；不能据此否定全部 CX、MaleCNS 或生物通路。",
              "三层共同的状态差异不证明沿指定边集的因果传播。PFL3 有固定背景输入；DN 自身也可能保留提示期状态。本轮没有实施通路干预。",
              "若坚持原生输出研究，下一项应为有独立依据的模型／数据修订设计；若改做表征或 reservoir，须明确允许人工读出的新目标。本轮不调参挽救阴性。", "",
              "## 工件", "",
              "- [状态与脉冲过程](state_and_spikes.png)：全部 24 对平均；绿色区间为预定主要窗口。",
              "- [DNa02 全部配对输出](dna02_pair_outputs.png)：原始左右计数、差值及首个预定配对栅格图。",
              "- state_pair_differences.csv、cell_spike_counts.csv、pair_output_metrics.csv：完整逐对／逐细胞指标。",
              "- traces/：48 条完整提示和延迟轨迹；s 是每个内部步的实际事件，不是末步抽样。",
              "- protocol.json、catalog.json、inputs.npz、graph_O.npz、source/、validation.json、execution.md：冻结设置和实际执行依据。", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
