"""Analyze the frozen PFN pilot; no fits, alternative windows or new model runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def centered(values):
    return values - values.mean(axis=0, keepdims=True) - values.mean(axis=1, keepdims=True) + values.mean()


def alignment(template, response):
    t, r = centered(template), centered(response)
    tnorm, rnorm = float(np.linalg.norm(t)), float(np.linalg.norm(r))
    assert tnorm > 0
    return (float(np.sum(t * r) / (tnorm * rnorm)) if rnorm > 0 else 0.0), rnorm


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from history_q1_run import write_csv, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    status = json.loads((out / "run_status.json").read_text())
    assert status["status"] == "simulation_complete" and status["counts"]["branches_completed"] == 64
    protocol = json.loads((out / "protocol.json").read_text())
    catalog = json.loads((out / "catalog.json").read_text())
    with (out / "branches.csv").open() as stream:
        records = list(csv.DictReader(stream))
    with np.load(out / "inputs.npz") as data:
        templates = data["templates"].copy()
    ports, maps = protocol["ports"], protocol["mappings"]
    responses = np.zeros((4, 4, 4, 19), dtype=np.int64)
    per_condition, auxiliary = [], []
    for record in records:
        g, m, h = int(record["port_index"]), maps.index(record["mapping"]), int(record["phase_index"])
        with np.load(out / "traces" / (record["branch_id"] + ".npz")) as data:
            s, tick = data["s"], data["tick"]
            auxiliary.append(data["auxiliary"].copy())
            mask = (tick > 200) & (tick <= 400)
            count = s[mask].sum(axis=0)
            responses[g, m, h] = count[catalog["groups"]["hDeltaB"]]
            row = dict(record)
            for group, columns in catalog["groups"].items():
                row[group + "_primary_spikes"] = int(count[columns].sum())
                row[group + "_cue_spikes"] = int(s[:, columns].sum())
            per_condition.append(row)
    write_csv(out / "condition_counts.csv", per_condition)
    anchors = np.stack(auxiliary)
    diagnostic = dict(group_spikes={group: dict(
        cue_total=sum(int(r[group + "_cue_spikes"]) for r in per_condition),
        cue_min=min(int(r[group + "_cue_spikes"]) for r in per_condition),
        cue_max=max(int(r[group + "_cue_spikes"]) for r in per_condition),
        primary_total=sum(int(r[group + "_primary_spikes"]) for r in per_condition))
        for group in catalog["groups"]},
        active_port_cue_min=min(int(r[r["port"] + "_cue_spikes"]) for r in per_condition),
        active_port_cue_max=max(int(r[r["port"] + "_cue_spikes"]) for r in per_condition),
        hDeltaB_anchor_v_min=float(anchors[:, :, catalog["groups"]["hDeltaB"], 0].min()),
        hDeltaB_anchor_v_max=float(anchors[:, :, catalog["groups"]["hDeltaB"], 0].max()),
        hDeltaB_anchor_I_min=float(anchors[:, :, catalog["groups"]["hDeltaB"], 1].min()),
        hDeltaB_anchor_I_max=float(anchors[:, :, catalog["groups"]["hDeltaB"], 1].max()),
        auxiliary_anchor_ms=catalog["auxiliary_anchor_ms"],
        scope="saved diagnostic anchors only, not continuous voltage extrema or replacement endpoints")
    write_json(out / "diagnostics.json", diagnostic)
    metrics, port_results = [], []
    for g, port in enumerate(ports):
        scores, norms = [], []
        for m, mapping in enumerate(maps):
            k, norm = alignment(templates[g], responses[g, m])
            scores.append(k); norms.append(norm)
            metrics.append(dict(port=port, mapping=mapping, K=k, spatial_response_norm=norm,
                                no_spatial_response=norm == 0, primary_spikes=int(responses[g, m].sum())))
        control = float(np.mean(scores[1:]))
        has_response = norms[0] > 0
        passed = has_response and scores[0] > 0 and scores[0] > control
        port_results.append(dict(port=port, A0_K=scores[0], permutation_mean_K=control,
            DeltaK=scores[0] - control, A0_has_spatial_response=has_response, meets_port_criterion=passed))
    write_csv(out / "alignment_metrics.csv", metrics)
    write_csv(out / "port_results.csv", port_results)
    summary = dict(primary_DeltaK=float(np.mean([p["DeltaK"] for p in port_results])),
        ports=port_results, ports_meeting_criterion=sum(p["meets_port_criterion"] for p in port_results),
        four_port_feasible=all(p["meets_port_criterion"] for p in port_results),
        new_branches=64, model_s=27.6, new_graphs=0, fitted_readouts=0, robot_runs=0,
        claim_scope="input-alignment feasibility on one graph, not topology advantage or coordinate transformation",
        next="stop completed batch; no automatic expansion")
    write_json(out / "summary.json", summary)
    np.savez_compressed(out / "responses.npz", counts=responses, templates=templates)
    fig, axes = plt.subplots(4, 5, figsize=(16, 10), constrained_layout=True)
    for g, port in enumerate(ports):
        for column, values in enumerate([templates[g]] + list(responses[g])):
            im = axes[g, column].imshow(centered(values), aspect="auto", cmap="coolwarm")
            axes[g, column].set_title(port + ": " + (["template"] + maps)[column])
            axes[g, column].set_yticks(range(4), ["0", "90", "180", "270"])
            axes[g, column].set_xlabel("hDeltaB cell, saved index order")
            fig.colorbar(im, ax=axes[g, column], shrink=0.6)
    fig.savefig(out / "spatial_patterns.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for m, mapping in enumerate(maps):
        ax.bar(np.arange(4) + (m - 1.5) * 0.19,
               [r["K"] for r in metrics if r["mapping"] == mapping], width=0.19, label=mapping)
    ax.set_xticks(range(4), ports); ax.set_ylabel("K, fixed anatomical template")
    ax.axhline(0, color="gray", lw=0.8); ax.legend()
    fig.savefig(out / "alignment_scores.png", dpi=150)
    plt.close(fig)
    table = "\n".join(f"| {p['port']} | {p['A0_K']:.6f} | {p['permutation_mean_K']:.6f} | {p['DeltaK']:.6f} | {'通过' if p['meets_port_criterion'] else '未通过'} |" for p in port_results)
    decision = ("四端口均满足预定可行性条件，但这不是拓扑优势或生理坐标变换证据。"
                if summary["four_port_feasible"] else
                "未满足完整四路机制的预定推进条件；本批停止，不追加增益、窗口或排列。")
    diagnostic_text = (
        f"\n\n每条分支被直接刺激的 PFN 端口在完整提示期产生 {diagnostic['active_port_cue_min']}–"
        f"{diagnostic['active_port_cue_max']} 个脉冲，输入确实激活了上游。全部 64 条分支合计，"
        f"hDeltaB 提示期脉冲 {diagnostic['group_spikes']['hDeltaB']['cue_total']}，"
        f"hDeltaA/I/M 分别为 {diagnostic['group_spikes']['hDeltaA']['cue_total']}/"
        f"{diagnostic['group_spikes']['hDeltaI']['cue_total']}/"
        f"{diagnostic['group_spikes']['hDeltaM']['cue_total']}。"
        "完整 400 ms 也未出现 hDeltaB 放电，不能只归因为主要窗口选择。"
        if diagnostic['group_spikes']['hDeltaB']['cue_total'] == 0 else "")
    (out / "report.md").write_text(
        "# PFN→hDeltaB 输入对齐小试\n\n"
        f"完成 64 条分支、一次共享预运行，共 27.6 模型秒。{decision}\n\n"
        f"主要 DeltaK={summary['primary_DeltaK']:.6f}；满足条件的端口 {summary['ports_meeting_criterion']}/4。\n\n"
        "| 端口 | A0 K | 三排列平均 K | 差值 | 预定端口判定 |\n|---|---:|---:|---:|---|\n" + table +
        "\n\n主窗口为提示后 (0.2,0.4] 秒，4×19 图样双中心化后与运行前固定的解剖模板比较。"
        "PFN/hDeltaB 及辅助群体的逐条件计数见 condition_counts.csv；零响应标记和全部排列分数见 alignment_metrics.csv。" + diagnostic_text + "\n\n" +
        "![固定模板与所有空间响应](spatial_patterns.png)\n\n![各输入对应关系评分](alignment_scores.png)\n\n"
        "图保持完全相同，P1–P3 只重排组内输入。模板来自当前连接，因此一致性只反映该投影被当前动力学利用的程度。"
        "没有独立物理坐标目标、严格重连对照或训练读出；三排列不构成独立网络重复，不报告拓扑优势显著性。\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
