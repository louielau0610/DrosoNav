"""Analyze saved T1F degradation trials without changing the experiment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from history_q1_run import write_csv, write_json
from degradation_run import CONDITIONS, DROPOUT


def interval(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return tuple(map(float, np.quantile(finite, [.025, .975]))) if len(finite) else (None, None)


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float), where=denominator != 0)


def fmt(value):
    if isinstance(value, str):
        return value
    return "NA" if value is None or not np.isfinite(value) else f"{value:.4f}"


def table(headers, rows):
    return "| " + " | ".join(headers) + " |\n|" + "|".join(["---"] * len(headers)) + "|\n" + "\n".join(
        "| " + " | ".join(str(v) for v in row) + " |" for row in rows) + "\n"


def analyze(out):
    status = json.loads((out / "run_status.json").read_text())
    assert status["status"] == "simulation_complete"
    selection = json.loads((out / "addback_selection.json").read_text())
    motif_catalog = json.loads((out / "motif_catalog.json").read_text())
    rewire_catalog = json.loads((out / "rewire_catalog.json").read_text())
    counts = json.loads((out / "execution_counts.json").read_text())
    add = selection["addback_model"]
    motifs = list(motif_catalog["motifs"])
    models = ["O", "FF"] + [f"R{i}" for i in range(1, 9)] + ["O-minus-" + m for m in motifs] + [add]
    records = []
    success, abstain = {}, {}
    for model in models:
        with (out / "scores" / (model + ".csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        records.extend(rows)
        success[model] = np.array([int(r["success"]) for r in rows], dtype=float).reshape(9, 128, 2).mean(2)
        abstain[model] = np.array([int(r["abstain"]) for r in rows], dtype=float).reshape(9, 128, 2).mean(2)
    write_csv(out / "trial_scores.csv", records)
    assert len(records) == counts["trials"] == len(models) * 9 * 256
    rng = np.random.default_rng(2026103001)
    resample = rng.integers(0, 128, (2000, 128))
    stats, boot = {}, {}
    summary, clean = [], []
    for model in models:
        s = success[model].mean(1)
        b = success[model][:, resample].mean(2).T
        ret = ratio(s, np.full_like(s, s[0]))
        br = ratio(b, b[:, [0]])
        auc = float(np.trapz(s[:5], DROPOUT / .8))
        ra = float(np.trapz(ret[:5], DROPOUT / .8))
        ba = np.trapz(b[:, :5], DROPOUT / .8, axis=1)
        bra = np.trapz(br[:, :5], DROPOUT / .8, axis=1)
        stats[model] = dict(S=s, Retention=ret, DeltaS=s[0] - s, AUC_deg=auc, AUC_retention=ra,
                            clean_abstain=float(abstain[model][0].mean()))
        boot[model] = dict(S=b, Retention=br, DeltaS=b[:, [0]] - b, AUC_deg=ba, AUC_retention=bra)
        for j, condition in enumerate(CONDITIONS):
            lo, hi = interval(b[:, j])
            rlo, rhi = interval(br[:, j])
            summary.append(dict(model=model, condition=condition, dropout_fraction=float(DROPOUT[j]) if j < 5 else "NA",
                trials=256, independent_mirror_pairs=128, S=float(s[j]), S_low=lo, S_high=hi,
                DeltaS=float(s[0] - s[j]), Retention=float(ret[j]) if np.isfinite(ret[j]) else "NA",
                Retention_low=rlo if rlo is not None else "NA", Retention_high=rhi if rhi is not None else "NA",
                abstain_rate=float(abstain[model][j].mean()), AUC_deg=auc,
                AUC_retention=ra if np.isfinite(ra) else "NA"))
        alo, ahi = interval(ba)
        clean.append(dict(model=model, clean_S=float(s[0]), clean_abstain_rate=float(abstain[model][0].mean()),
            AUC_deg=auc, AUC_low=alo, AUC_high=ahi, AUC_retention=ra if np.isfinite(ra) else "NA"))
    write_csv(out / "degradation_summary.csv", summary)
    write_csv(out / "network_clean_scores.csv", clean)
    write_csv(out / "rewired_summary.csv", [r for r in summary if r["model"] in ["O"] + models[2:10]])
    write_csv(out / "motif_ablation.csv", [r for r in summary if r["model"] == "O" or r["model"].startswith("O-minus-")])
    write_csv(out / "motif_addback.csv", [r for r in summary if r["model"] in ("O", "FF", add)])
    comparisons = []
    pairs = [("O", m) for m in models if m != "O"] + [(add, "FF")]
    for a, b in pairs:
        for metric in ("AUC_deg", "AUC_retention"):
            point = stats[a][metric] - stats[b][metric]
            lo, hi = interval(boot[a][metric] - boot[b][metric])
            comparisons.append(dict(contrast=a + " - " + b, condition="random_curve", metric=metric,
                difference=float(point) if np.isfinite(point) else "NA", low=lo, high=hi))
        for j, condition in enumerate(CONDITIONS):
            for metric, direction in (("S", 1), ("Retention", 1), ("DeltaS", -1)):
                # DeltaS advantage: comparator drop minus focal drop; positive means focal degrades slower.
                point = direction * (stats[a][metric][j] - stats[b][metric][j])
                lo, hi = interval(direction * (boot[a][metric][:, j] - boot[b][metric][:, j]))
                comparisons.append(dict(contrast=a + " - " + b, condition=condition,
                    metric="drop_advantage" if metric == "DeltaS" else metric,
                    difference=float(point) if np.isfinite(point) else "NA", low=lo, high=hi))
    write_csv(out / "paired_comparisons.csv", comparisons)
    # The existing fusion strata remain visible; no new task or scoring rule.
    strata = []
    for m in models:
        for c in CONDITIONS:
            for conflict in ("False", "True"):
                for reliable in ("LC4", "LPLC2"):
                    rows = [r for r in records if r["model"] == m and r["condition"] == c
                            and r["conflict"] == conflict and r["reliable_stream"] == reliable]
                    strata.append(dict(model=m, condition=c, conflict=conflict, reliable_stream=reliable,
                        trials=len(rows), S=float(np.mean([int(r["success"]) for r in rows]))))
    write_csv(out / "fusion_strata.csv", strata)
    plot_results(out, models, stats, motifs, add)
    make_report(out, models, stats, boot, comparisons, motifs, add, selection,
                motif_catalog, rewire_catalog, counts, status)
    write_json(out / "analysis_status.json", dict(status="complete", scored_rows=len(records),
        unique_networks=len(models), independent_mirror_pairs=128, figures=6, report="report.md"))
    print(f"Complete: {len(records)} scored trials, 6 figures, report.md", flush=True)


def plot_results(out, models, stats, motifs, add):
    plt.rcParams.update({"font.size": 10, "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    colors = dict(O="#175b9a", FF="#dc7b22")
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(out / name, dpi=170)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for axis, metric, label in zip(axes, ("S", "DeltaS", "Retention"), ("Success S(d)", "Drop S(0)-S(d)", "Retention S(d)/S(0)")):
        for i, m in enumerate(models[2:10]):
            axis.plot(DROPOUT * 100, stats[m][metric][:5], color=".68", alpha=.8, lw=1,
                      label="R1-R8 (each)" if i == 0 else None)
        for m in ("O", "FF"):
            axis.plot(DROPOUT * 100, stats[m][metric][:5], "o-", color=colors[m], lw=2, label=m)
        axis.set(xlabel="Input neurons disabled (%)", ylabel=label)
        axis.grid(alpha=.15)
    axes[0].legend()
    fig.suptitle("Frozen T1F: random input-neuron loss (128 mirror pairs)")
    finish(fig, "random_dropout_curves.png")
    for name, indices, title in (("modality_loss.png", [0, 5, 6], "Single modality loss"),
                                  ("unilateral_loss.png", [0, 7, 8], "Unilateral sensory loss")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        x = np.arange(3)
        for axis, metric in zip(axes, ("S", "Retention")):
            for k, m in enumerate(("O", "FF")):
                axis.bar(x + (k - 1) * .24, stats[m][metric][indices], width=.23, label=m, color=colors[m])
            values = np.array([stats[m][metric][indices] for m in models[2:10]])
            means = [float(np.mean(v[np.isfinite(v)])) if np.any(np.isfinite(v)) else np.nan for v in values.T]
            axis.bar(x + .24, means, width=.23, color=".8", label="R mean (valid only)")
            for i, value in enumerate(values):
                axis.scatter(x + .24 + (i - 3.5) * .016, value, color=".35", s=12)
            axis.set(xticks=x, xticklabels=[CONDITIONS[i] for i in indices], ylabel=metric)
            axis.grid(axis="y", alpha=.15)
            if not np.isfinite(values).any():
                axis.text(.03, .04, "R1-R8: Retention NA (clean S=0)", transform=axis.transAxes, fontsize=9)
        axes[0].legend(fontsize=8)
        fig.suptitle(title + "; dots = each rewired graph")
        finish(fig, name)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for axis, indices, labels in ((axes[0], [1, 2, 3, 4], ["20%", "40%", "60%", "80%"]),
                                  (axes[1], [5, 6, 7, 8], list(CONDITIONS[5:]))):
        values = [[stats[m]["Retention"][i] for m in models[2:10]] for i in indices]
        valid_positions = [i for i, v in enumerate(values) if np.isfinite(v).any()]
        if valid_positions:
            axis.boxplot([np.asarray(values[i])[np.isfinite(values[i])] for i in valid_positions],
                         positions=valid_positions, widths=.45, showfliers=False)
        else:
            axis.text(.03, .05, "R1-R8: distribution unavailable\nAll clean S=0; Retention=NA",
                      transform=axis.transAxes, fontsize=10)
        for j, v in enumerate(values):
            axis.scatter(j + np.linspace(-.14, .14, 8), v, color=".4", s=15)
        axis.plot(range(len(indices)), stats["O"]["Retention"][indices], "o-", color=colors["O"], label="Original")
        axis.plot(range(len(indices)), stats["FF"]["Retention"][indices], "s--", color=colors["FF"], label="FF")
        axis.set(xticks=range(len(indices)), xticklabels=labels, ylabel="Retention (8 graph instances)")
        axis.grid(axis="y", alpha=.15)
    axes[0].legend()
    fig.suptitle("Original versus all 8 matched rewired networks")
    finish(fig, "rewired_retention.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ablations = ["O"] + ["O-minus-" + m for m in motifs]
    for m in ablations:
        axes[0].plot(DROPOUT * 100, stats[m]["S"][:5], "o-", label=m)
    axes[0].set(xlabel="Input neurons disabled (%)", ylabel="Success S(d)")
    axes[0].legend(fontsize=8)
    axes[1].bar(range(len(ablations)), [stats[m]["AUC_deg"] for m in ablations], color=["#175b9a"] + [".65"] * len(motifs))
    axes[1].set(xticks=range(len(ablations)), xticklabels=ablations, ylabel="AUC_deg (raw success, x=d/0.8)")
    axes[1].tick_params(axis="x", rotation=22)
    fig.suptitle("Graph-defined necessity interventions")
    finish(fig, "motif_ablation.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, metric in zip(axes, ("S", "Retention")):
        for m, color in (("O", colors["O"]), ("FF", colors["FF"]), (add, "#378348")):
            axis.plot(DROPOUT * 100, stats[m][metric][:5], "o-", color=color, label=m)
        axis.set(xlabel="Input neurons disabled (%)", ylabel=metric)
        axis.grid(alpha=.15)
        axis.legend()
    fig.suptitle("One add-back; selected only by largest raw AUC_deg ablation loss")
    finish(fig, "motif_addback.png")


def make_report(out, models, stats, boot, comparisons, motifs, add, selection, motif_catalog, rewires, counts, status):
    def contrast(a, b, metric, condition="random_curve"):
        row = next(r for r in comparisons if r["contrast"] == a + " - " + b and r["metric"] == metric and r["condition"] == condition)
        return f"{fmt(row['difference'])} [{fmt(row['low'])}, {fmt(row['high'])}]"
    o, ff = stats["O"], stats["FF"]
    rs = [stats[m] for m in models[2:10]]
    selected = selection["selected_motif"]
    ab = stats["O-minus-" + selected]
    ad = stats[add]
    drop_ff = ff["DeltaS"] - o["DeltaS"]
    drop_r = np.mean([r["DeltaS"] for r in rs], axis=0) - o["DeltaS"]
    jff, jr = 1 + int(np.argmax(drop_ff[1:])), 1 + int(np.argmax(drop_r[1:]))
    below = sum(o["AUC_retention"] > r["AUC_retention"] for r in rs)
    raw_below = sum(o["AUC_deg"] > r["AUC_deg"] for r in rs)
    valid_r = sum(np.isfinite(r["AUC_retention"]) for r in rs)
    positive_ff = o["AUC_retention"] > ff["AUC_retention"]
    if valid_r == 0:
        classification = "原图与FF的退化曲线存在局部交叉；八张重连图的clean成功率全部为0，其Retention按协议为NA，无法据本批判断原图是否比重连图“退化更慢”。不能把重连图正常任务失败转述为原图graceful degradation优势，也不能据此宣布情况A的曲线等价。"
    elif positive_ff and below == 8:
        classification = "情况 B 的候选模式：原图在曲线保持率上超过 FF 和全部八张重连图；仍须结合配对区间与零模型限制判断。"
    elif not positive_ff and below < 8:
        classification = "未观察到相对 FF 且相对全部匹配重连图的一致性退化鲁棒优势，接近情况 A；局部条件差异单独报告。"
    else:
        classification = "结果为混合模式：只有部分比较或条件呈现更慢下降，不能归为统一的 MaleCNS 特异性鲁棒优势。"
    lines = ["# MaleCNS T1F 感知退化正式实验\n",
        f"执行完成，日期按 Asia/Taipei 记录于 protocol.json。{counts['networks']} 个网络配置 × 9 条件 × 256 trial = **{counts['trials']:,} 条网络 trial**，共 {counts['model_seconds']:,.0f} 模型秒；独立统计单位为 **128 个镜像对**，不是全部退化版本或时间点。墙钟 {status['wall_seconds']/60:.1f} 分钟。无机器人实验。\n",
        "## 核心判断\n",
        classification + " 本轮以退化曲线与结构干预为中心，不以 clean accuracy 排名代替鲁棒性结论。\n",
        "## 五个问题\n",
        "### 1. Original 是否比 FF 掉得更慢？\n",
        f"O/FF 的 clean S 分别为 {fmt(o['S'][0])}/{fmt(ff['S'][0])}；raw AUC_deg 为 {fmt(o['AUC_deg'])}/{fmt(ff['AUC_deg'])}，保持率曲线面积为 {fmt(o['AUC_retention'])}/{fmt(ff['AUC_retention'])}。O−FF 的保持率面积差及配对 95% 区间：**{contrast('O', 'FF', 'AUC_retention')}**；raw AUC 差：{contrast('O', 'FF', 'AUC_deg')}。\n",
        f"在 80% 缺失处 O/FF 的 DeltaS={fmt(o['DeltaS'][4])}/{fmt(ff['DeltaS'][4])}，Retention={fmt(o['Retention'][4])}/{fmt(ff['Retention'][4])}。逐点方向可能不同，完整曲线见下表和 random_dropout_curves.png。{'总体保持率面积支持 O 相对 FF 较慢下降的候选。' if positive_ff else '总体保持率面积不支持 O 比 FF 下降更慢。'}\n",
        "### 2. Original 是否比 matched rewired networks 掉得更慢？\n",
        f"O 的 raw AUC 高于 {raw_below}/8 张重连图；仅 {valid_r}/8 张的保持率面积可定义，可定义者中O高于 {below} 张。八张图均由预定种子生成并全部报告，没有按成绩筛选。八张图是八个有限零模型实例，不能把镜像对数乘八当作独立图样本。\n",
        "若clean S=0，DeltaS在退化后可能为负，表示从地板上改善，不能据此称重连更鲁棒；Retention及其差值区间均为NA。固定接口下的raw任务差异仍是真实结果，但不足以分离正常方向传递损失与退化速度。在当前约束下不重校准、不另选图。\n",
        table(["网络", "clean S", "clean弃权率", "AUC_deg", "保持率面积", "80% Retention", "O−R 保持率面积 [95% CI]"],
              [[m, fmt(stats[m]['S'][0]), fmt(stats[m]['clean_abstain']), fmt(stats[m]['AUC_deg']), fmt(stats[m]['AUC_retention']), fmt(stats[m]['Retention'][4]),
                contrast("O", m, "AUC_retention")] for m in models[2:10]]),
        "### 3. 哪一种退化条件下差异最大？\n",
        "这里预先使用 comparator 的 DeltaS 减 O 的 DeltaS 衡量“下降更慢”，正数有利于 O；不按最高绝对成功率挑条件。\n",
        f"相对 FF，最大观测下降优势在 **{CONDITIONS[jff]}**：{fmt(drop_ff[jff])}，配对区间 {contrast('O', 'FF', 'drop_advantage', CONDITIONS[jff])}。相对八张 R 的均值，最大观测下降差值在 **{CONDITIONS[jr]}**：{fmt(drop_r[jr])}；由于R的clean地板效应，这只是代数差，不能解释为原图的鲁棒性优势。这是已规定条件中的描述性最大值，没有扩展条件或事后搜索窗口。\n",
        table(["条件", "O S", "FF S", "R均值 S", "O Retention", "FF Retention", "O对FF下降优势", "O对R均值下降优势"],
              [[c, fmt(o['S'][i]), fmt(ff['S'][i]), fmt(np.mean([r['S'][i] for r in rs])), fmt(o['Retention'][i]),
                fmt(ff['Retention'][i]), fmt(drop_ff[i]), fmt(drop_r[i])] for i, c in enumerate(CONDITIONS)]),
        "单模态关闭并不改变原任务真值；若丢失的是可靠流，保留的不可靠流可能与真值冲突。单侧关闭会移除某侧本身的方向证据；不能将仍有输出等同于正确补偿。按 conflict/reliable_stream 的既有分层见 fusion_strata.csv。\n",
        "### 4. 删除哪种结构导致最大鲁棒性损失？\n",
        f"按运行前固定的 **raw AUC_deg(O)−raw AUC_deg(O−M)** 规则，选择 **{selected}**。其 raw AUC 下降 {fmt(o['AUC_deg']-ab['AUC_deg'])}，配对区间 {contrast('O', 'O-minus-'+selected, 'AUC_deg')}。clean S 同时变化 {fmt(o['S'][0]-ab['S'][0])}；保持率面积差 {contrast('O', 'O-minus-'+selected, 'AUC_retention')}。因此 raw AUC 损失不能自动解释为对退化特异的损失，须同时看 clean 和 Retention。\n",
        "本图中M3覆盖全部corridor边，也包含311条直接感觉→DNp01边。删除M3会连直接输出通路一起切断；其零分不能单独证明局部递归对容错必要。\n",
        table(["删除结构", "边数", "clean S", "clean损失", "AUC_deg", "AUC损失", "保持率面积", "LC4_off S", "LPLC2_off S", "left_off S", "right_off S"],
              [[m, motif_catalog['motifs'][m]['edges'], fmt(stats['O-minus-'+m]['S'][0]), fmt(o['S'][0]-stats['O-minus-'+m]['S'][0]),
                fmt(stats['O-minus-'+m]['AUC_deg']), fmt(selection['deletion_losses'][m]), fmt(stats['O-minus-'+m]['AUC_retention'])]
               + [fmt(stats['O-minus-'+m]['S'][i]) for i in (5, 6, 7, 8)] for m in motifs]),
        "情况 C 需要原有退化优势在干预后丢失，尤其在 clean 变化小时更有辨识力。若原图本来没有一致优势，或删除结构同时破坏正常传递，本实验只支持对所定义边集合的因果依赖，不能宣布发现特异性容错机制。\n",
        "### 5. 加入 FF 后能否恢复鲁棒性？\n",
        f"只运行一次 **{add}**，新增 {selection['added_edges']} 条原始有效边，没有再归一化或组合搜索。raw AUC 相对 FF 的变化及区间：**{contrast(add, 'FF', 'AUC_deg')}**；保持率面积变化：**{contrast(add, 'FF', 'AUC_retention')}**。\n",
        f"80%缺失下确有局部点估计改善：相对FF的S变化 {contrast(add, 'FF', 'S', 'drop80')}，Retention变化 {contrast(add, 'FF', 'Retention', 'drop80')}。两项区间均包含0，且整体面积没有提高，故本批不提供稳健的局部或整体充分性证据。\n",
        table(["模型", "clean S", "AUC_deg", "保持率面积", "60% S", "80% S", "80% Retention"],
              [[m, fmt(stats[m]['S'][0]), fmt(stats[m]['AUC_deg']), fmt(stats[m]['AUC_retention']), fmt(stats[m]['S'][3]),
                fmt(stats[m]['S'][4]), fmt(stats[m]['Retention'][4])] for m in ('FF', add, 'O')]),
        f"{'点估计显示加回后 raw AUC 与保持率面积均提高，具有部分充分性候选证据；区间及各条件是否一致仍决定证据强弱。' if ad['AUC_deg'] > ff['AUC_deg'] and ad['AUC_retention'] > ff['AUC_retention'] else '未同时恢复 raw AUC 与保持率面积，不能据此宣布该结构具有退化鲁棒性的充分性。'} 若选中结构覆盖大部分 corridor，add-back 仅说明较宽通路恢复，不代表已经定位一个紧凑可迁移模块。该候选由同一留出集选择，必要性和充分性结果仍属单批探索性结构定位；没有另开确认集。\n",
        "## 固定实现与统计口径\n",
        "复用 V1 当前 RateNetwork、MaleCNS v1.0 选定类型子图、原始有效权重、类型与递质符号、列归一化、分型递归除法归一化。gain=20、tau=50 ms、r_max=80、norm_k=2、dt=5 ms；LC4/LPLC2 幅度均54。每条从零初态推进200步，DNp01 在索引159读取。O、重连、消融沿用 V1 O 的无标签输出缩放；FF 和 add-back 沿用 V1 FF 缩放。阈值±.05与弃权计失败不变；未给新网络重新校准。因而比较包含冻结输出接口对拓扑改变的实际敏感性。\n",
        "scenes('T1F',256,2026102701,'holdout') 保持既有生成分布，128对严格左右镜像；可靠模态、冲突与z按原生成器分布。使用独立于V1的种子生成全新留出；base_trials.npz 保存实际归一化输入和幅度54后的外部输入。每端口关闭 round(d*n) 个神经元，端口大小71/55/94/91，实际比例见 mask_counts.csv。每对固定随机排列的前缀产生嵌套缺失，各模型共享同一mask；整条trial仅置零外部输入，未强制静默网络内输入节点。degradation_masks.npz 可与 base_trials.npz 相乘恢复每条实际退化输入。\n",
        "S(d)复用既有T1F成功定义；DeltaS=S(0)−S(d)；Retention=S(d)/S(0)，S(0)=0时为NA。AUC_deg是S曲线在x=d/.8的梯形积分，五点权重为[.125,.25,.25,.25,.125]；保持率面积另外标注，不能混作选择motif的指标。raw AUC同时受clean和退化影响，较小DeltaS也可能来自较低clean或地板效应；报告三者避免误读。\n",
        "95%区间为2000次镜像对聚类配对bootstrap，固定种子2026103001，所有条件/模型采用同一重采样索引。区间反映输入场景抽样，不是对所有可能重连图的总体推断；同一mask内镜像与所有退化条件不当独立重复。最大条件与motif选择不作校正后的显著性宣称。所有8张图、全部预定条件均报告。\n",
        "## 图结构与重连约束\n",
        f"有效 corridor 包含 {len(motif_catalog['corridor_nodes'])} 节点、{motif_catalog['corridor_edges']} 边；直接感觉→DNp01边 {motif_catalog['direct_edges']}。M1三跳汇聚节点 {len(motif_catalog['M1_convergence_nodes'])} 个。左右仅用既有 somaSide，未知侧节点 {motif_catalog['unknown_side_nodes']} 个，未知侧边不纳入M4。\n",
        table(["结构", "预定定义", "边数"], [[m, motif_catalog['motifs'][m]['definition'], motif_catalog['motifs'][m]['edges']] for m in motifs]),
        "M1删共享中间节点的全部corridor入边；M2删完整有向可达corridor的非直接边，包含递归walk，不能当作互不重叠的简单路径分解。motif可以重叠，边索引与交集计数在 motif_edges.npz / motif_catalog.json；单项消融效应不能相加，也未控制删边数或活动幅度。有向边corridor未显式表示RateNetwork分型归一化引入的隐式群体耦合；图上不在corridor的节点也可能通过归一化分母影响输出。这些是本模型图干预的必要性候选，不是生物系统中排他的结构证明。\n",
        "重连在source type / source sign / target type块内做双边交换，保持节点、逐节点入/出度、类型约束、兴奋抑制源类别、全体原始raw count与有效权重集合、每目标的入边权重集合；自环固定，不引入新自环或重复边。原始权重随目标保留，不重新归一化。每个可交换非自环边20个固定预算提案，不按性能选图。出权重强度与左右混合不匹配；类型块和稠密连接限制了可破坏的结构，因此是有约束零模型，不代表任意重连。\n",
        table(["网络", "种子", "成功交换", "原始边保留率", "改变权重格数", "必要匹配校验"],
              [[r['model'], r['seed'], r['accepted_swaps'], fmt(r['original_edge_retention']), r['changed_weight_entries'],
                '全部通过' if all(r['checks'].values()) else '未通过'] for r in rewires['networks']]),
        "## 图与数据\n",
        "- random_dropout_curves.png：S、DeltaS和Retention，O/FF及全部R。\n- modality_loss.png、unilateral_loss.png：成功率与保持率，R均值及8个实例点。\n- rewired_retention.png：八图分布及O/FF。\n- motif_ablation.png、motif_addback.png：必要性与唯一充分性干预。\n",
        "主文件：protocol.json、base_trials.npz、degradation_masks.npz、rewire_catalog.json、motif_catalog.json、trial_scores.csv、degradation_summary.csv、rewired_summary.csv、motif_ablation.csv、motif_addback.csv、network_clean_scores.csv。辅助：paired_comparisons.csv、fusion_strata.csv、mask_counts.csv、motif_edges.npz、effective_matrices.npz、addback_matrix.npz、rewired_graphs/、traces/、trial_records.json、addback_selection.json、execution_counts.json和源文件快照。\n",
        "运行命令：`.venv/bin/python analysis/degradation_run.py --output results/malecns_history_v1/degradation_20261027_01`。只重建报告与图：`.venv/bin/python analysis/degradation_analyze.py --output <已完成目录>`。不覆盖此前实验，未新增任务、输入噪声、参数扰动、训练、读出搜索或后续motif组合。连接数据与历史依赖来源见 protocol.json 与 validation.json。\n"]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    analyze(parser.parse_args().output.resolve())
