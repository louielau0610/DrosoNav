"""Frozen DNp01 primary scoring and separately labelled negative-only probes."""
import argparse
import json
from pathlib import Path

import numpy as np

from history_q1_run import write_json, write_csv
from capacity_v1_tasks import TASKS, CONDITIONS, DT, port_means, side_pool, filtered, reference, alarm_outcome


def normal(values, calibration):
    s = np.asarray(calibration["scale"])
    return np.divide(values - np.asarray(calibration["baseline"]), s,
                     out=np.zeros_like(values), where=s > 1e-8)


def load_trace(out, config, record):
    with np.load(out / "traces" / config / (record["record_id"] + ".npz")) as data:
        return {k: data[k].copy() for k in data.files}


def ridge_fit(x, y, weight=None):
    if weight is None:
        weight = np.full(len(y), 1 / len(y))
    weight = weight / weight.sum()
    mean = np.sum(x * weight[:, None], axis=0)
    scale = np.sqrt(np.sum((x - mean) ** 2 * weight[:, None], axis=0))
    scale = np.where(scale > 1e-8, scale, 1.)
    z = (x - mean) / scale
    intercept = float(np.dot(weight, y))
    w = np.linalg.solve(z.T @ (weight[:, None] * z) + np.eye(x.shape[1]),
                        z.T @ (weight * (y - intercept)))
    return dict(mean=mean, scale=scale, w=w, intercept=intercept)


def ridge_predict(fit, x):
    return (x - fit["mean"]) / fit["scale"] @ fit["w"] + fit["intercept"]


def probe_sample(trace, record, feature):
    values = trace[feature]
    if record["task"] != "T3":
        return values[[record["read_index"]]].astype(float), np.array([float(record["label"])])
    time = (np.arange(len(values)) + 1) * DT
    mask = (time >= .2) & (time <= record["score_end"])
    target = (time[mask] >= record["tc"] - .3).astype(float) if record["label"] else np.zeros(mask.sum())
    return values[mask].astype(float), target


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    run = json.loads((out / "run_status.json").read_text())
    assert run["status"] == "simulation_complete"
    records = json.loads((out / "task_records.json").read_text())
    catalog = json.loads((out / "catalog.json").read_text())
    calibration = json.loads((out / "output_calibration.json").read_text())
    encoded = json.loads((out / "alarm_thresholds.json").read_text())
    thresholds = {name: np.inf if r["mode"] == "never" else -np.inf if r["mode"] == "always" else r["value"]
                  for name, r in encoded.items()}
    methods = ("O", "Z", "FF", "I", "U", "F250", "R")
    scores, detail = [], []
    holdout = [r for r in records if r["split"] == "holdout"]
    for record in holdout:
        with np.load(out / "stimuli" / (record["record_id"] + ".npz")) as data:
            ports = port_means(data["normalized"], catalog["port_sizes"])
        traces = {c: load_trace(out, c, record) for c in ("O", "Z", "FF")}
        outputs = {c: normal(traces[c]["dn"], calibration[c]) for c in ("O", "Z", "FF")}
        outputs.update(I=normal(side_pool(ports), calibration["I"]),
                       U=normal(side_pool(traces["Z"]["units"]), calibration["U"]),
                       F250=normal(side_pool(filtered(ports)), calibration["F250"]))
        analytic = reference(ports, record)
        for method in methods:
            row = {k: record[k] for k in ("record_id", "task", "condition", "scene", "unit", "label")}
            row.update(method=method, success=0, abstain=0, decision=0,
                       first_alarm=None, alarm=None, score=None)
            if record["task"] == "T3":
                value = analytic if method == "R" else outputs[method].mean(axis=1)
                row.update(alarm_outcome(value, record, thresholds[method]))
            else:
                i = record["read_index"]
                value = float(analytic[i] if method == "R" else outputs[method][i, 1] - outputs[method][i, 0])
                decision = 1 if value >= .05 else -1 if value <= -.05 else 0
                row.update(score=value, decision=decision, abstain=int(decision == 0),
                           success=int(decision == record["label"]))
            row.update(conflict=record.get("conflict", ""), reliable_stream=record.get("reliable_stream", ""))
            detail.append(row)
    write_csv(out / "trial_scores.csv", detail)
    for task in TASKS:
        for method in methods:
            for condition in CONDITIONS:
                subset = [r for r in detail if r["task"] == task and r["method"] == method and r["condition"] == condition]
                hit = np.mean([r["success"] for r in subset if r["label"]]) if task == "T3" else None
                false = np.mean([r["alarm"] for r in subset if not r["label"]]) if task == "T3" else None
                value = float(np.mean([r["success"] for r in subset]))
                good = bool(hit >= .8 and false <= .1) if task == "T3" else value >= .8
                scores.append(dict(task=task, method=method, condition=condition, success_rate=value,
                    abstain_rate=float(np.mean([r["abstain"] for r in subset])),
                    timely_hit=float(hit) if hit is not None else None,
                    false_alarm=float(false) if false is not None else None, engineering_reference_met=good))
    write_csv(out / "capability_scores.csv", scores)
    fusion = []
    for method in methods:
        for condition in CONDITIONS:
            for conflict in (False, True):
                for stream in ("LC4", "LPLC2"):
                    subset = [r for r in detail if r["task"] == "T1F" and r["method"] == method and
                              r["condition"] == condition and r["conflict"] == conflict and r["reliable_stream"] == stream]
                    fusion.append(dict(method=method, condition=condition, conflict=conflict,
                        reliable_stream=stream, trials=len(subset), success_rate=float(np.mean([r["success"] for r in subset])),
                        abstain_rate=float(np.mean([r["abstain"] for r in subset]))))
    write_csv(out / "fusion_strata.csv", fusion)
    comparisons, rng = [], np.random.default_rng(20261120)
    summary = {}
    for task in TASKS:
        summary[task] = {method: float(np.mean([r["success_rate"] for r in scores if r["task"] == task and r["method"] == method]))
                         for method in methods}
        for method in methods[1:]:
            o = [r for r in detail if r["task"] == task and r["method"] == "O"]
            b = {(r["record_id"]): r["success"] for r in detail if r["task"] == task and r["method"] == method}
            units = sorted({r["unit"] for r in o})
            delta = np.array([np.mean([r["success"] - b[r["record_id"]] for r in o if r["unit"] == unit]) for unit in units])
            distribution = delta[rng.integers(0, len(delta), (2000, len(delta)))].mean(axis=1)
            low, high = np.quantile(distribution, [.025, .975])
            comparisons.append(dict(task=task, contrast="O-" + method, difference=float(delta.mean()),
                                    lower=float(low), upper=float(high), independent_units=len(units)))
    write_csv(out / "paired_differences.csv", comparisons)
    # Diagnostic heads never affect any primary result or threshold.
    probes, fits = [], {}
    for task in TASKS:
        train = [r for r in records if r["task"] == task and
                 r["split"] == ("threshold_calibration" if task == "T3" else "diagnostic_calibration")]
        for config in ("O", "Z", "FF"):
            negative = [r["condition"] for r in scores if r["task"] == task and r["method"] == config and not r["engineering_reference_met"]]
            if not negative:
                continue
            for representation in ("state", "input_units"):
                source = config if representation == "state" else "Z"
                field = "state" if representation == "state" else "units"
                x, y, weights = [], [], []
                for r in train:
                    xx, yy = probe_sample(load_trace(out, source, r), r, field)
                    x.append(xx); y.append(yy); weights.append(np.full(len(yy), 1 / (len(train) * len(yy))))
                fit = ridge_fit(np.concatenate(x), np.concatenate(y), np.concatenate(weights))
                key = f"{task}_{config}_{representation}"
                fits.update({key + "_" + k: np.asarray(v) for k, v in fit.items()})
                for condition in negative:
                    mse, baseline, correct = [], [], []
                    for r in holdout:
                        if r["task"] != task or r["condition"] != condition:
                            continue
                        xx, yy = probe_sample(load_trace(out, source, r), r, field)
                        p = ridge_predict(fit, xx)
                        mse.append(float(np.mean((p - yy) ** 2)))
                        baseline.append(float(np.mean((fit["intercept"] - yy) ** 2)))
                        if task != "T3":
                            decision = np.where(p >= .05, 1, np.where(p <= -.05, -1, 0))
                            correct.append(float(np.mean(decision == yy)))
                    probes.append(dict(task=task, configuration=config, condition=condition, representation=representation,
                        features=len(fit["w"]), G=1 - float(np.mean(mse)) / float(np.mean(baseline)),
                        MSE=float(np.mean(mse)), sign_accuracy=float(np.mean(correct)) if correct else None,
                        scope="negative-only offline diagnosis; never primary task success"))
    write_csv(out / "negative_diagnostic_probes.csv", probes)
    np.savez_compressed(out / "diagnostic_fits.npz", **fits)
    result = dict(primary_S=summary, counts=run["counts"], exploratory_paired_differences=comparisons,
        diagnostic_state_dimension=catalog["diagnostic_dim"], diagnostic_input_dimension=4,
        selected_inputs=json.loads((out / "input_scales.json").read_text()),
        next="completed finite capability panel; no automatic tuning, new tasks, or topology claims")
    write_json(out / "summary.json", result)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, mode in zip(axes, ("clean", "S")):
        values = np.array([[summary[task][method] if mode == "S" else next(r["success_rate"] for r in scores
                          if r["task"] == task and r["method"] == method and r["condition"] == "clean")
                           for task in TASKS] for method in methods])
        im = ax.imshow(values, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(4), TASKS); ax.set_yticks(range(7), methods); ax.set_title(mode)
        for (i, j), value in np.ndenumerate(values): ax.text(j, i, f"{value:.2f}", ha="center", va="center")
        fig.colorbar(im, ax=ax)
    fig.savefig(out / "capability_panel.png", dpi=160); plt.close(fig)
    lines = ["# MaleCNS 独立计算能力面板 V1 结果", "",
        "DNp01为唯一主终点；诊断状态探针仅解释未达到工程参照的格子，不替换成绩。", "",
        f"完成 {run['counts']['records_completed']} 条网络记录，其中留出 {run['counts']['holdout']} 条。固定rate动力学；输入尺度见 input_scales.json。", "",
        "下表S为干净/噪声/缺失的等权均值，R是任务专用工程参考，不是神经输出。", "",
        "| 方法 | T1空间 | T1F融合 | T2累积 | T3报警 |", "|---|---:|---:|---:|---:|"]
    lines += ["| " + method + " | " + " | ".join(f"{summary[t][method]:.4f}" for t in TASKS) + " |" for method in methods]
    lines += ["", "![能力面板](capability_panel.png)", "", "## 完整网络分条件主结果", "",
              "| 任务 | 条件 | 成功分数 | 拒答 | 及时命中 | 误报 |", "|---|---|---:|---:|---:|---:|"]
    for r in scores:
        if r["method"] == "O":
            fmt = lambda x: "—" if x is None else f"{x:.4f}"
            lines.append(f"| {r['task']} | {r['condition']} | {r['success_rate']:.4f} | {r['abstain_rate']:.4f} | {fmt(r['timely_hit'])} | {fmt(r['false_alarm'])} |")
    lines += ["", "## 证据入口与边界", "",
        "所有逐试次成绩见 trial_scores.csv，融合可靠流分层见 fusion_strata.csv，配对区间见 paired_differences.csv。区间以场景/镜像对聚类，不把时间点或扰动副本当独立样本。", "",
        "阴性诊断见 negative_diagnostic_probes.csv。state是非直接输入群体均值，input_units是零连接单元的4维当前状态；容量不同。T3探针预测当前危险标签的误差，不代表在线报警。", "",
        "O胜过Z只说明连通性必要。与FF、I、U、F250比较才区分直接汇聚、编码和滤波；不存在本轮严格拓扑重连对照，不宣称MaleCNS原图优势。未训练任何神经边权或主任务分类器。", "",
        "物理场景为合成；特征输入不是完整视觉，DN报警也不是完整逃逸或机器人验证。本批按预算完成即停止。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(dict(primary_S=summary, records=run["counts"]["records_completed"],
                          diagnostic_features=catalog["diagnostic_dim"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
