"""Build a Markdown audit and per-episode failure appendix from saved results."""

import argparse
import json
from pathlib import Path

import numpy as np

from channel_competition.paper_statistics import rate
from channel_competition.paper_worlds import FAMILIES


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(value):
    low, high = value["wilson95"]
    return f"{value['count']}/{value['n']}，{100*value['rate']:.1f}% [{100*low:.1f}, {100*high:.1f}]"


def number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def probability(value):
    return "—" if value is None else f"{value:.4g}"


def failure_appendix(bench, pilot, field, output):
    lines = ["# 闭环失败索引", "", "MuJoCo 接触归到首个实际碰撞几何对。超时行记录末段进展和姿态。",
             "Go2-W 记录重建轮廓上的几何交叠和边界事件。", ""]
    static_timeouts = []
    for data in (bench, pilot):
        lines += [f"## {data['suite']}", "",
                  "| 方法 | 场景 | 事件 | 时刻 s | 净空 m | 末位姿 m, rad | 末 5 s 前进 x m | 轨迹 |",
                  "|---|---|---|---:|---:|---|---:|---|"]
        for row in data["episodes"]:
            if row["safe_completed"]:
                continue
            with np.load(row["source"]) as source:
                pose = source["pose"][-1]
                mask = int(np.searchsorted(source["time"], source["time"][-1] - 5.0))
                progress = pose[0] - source["pose"][mask, 0]
                if (data["suite"] == "heldout100" and row["preset"] == "flynav_core_s101"
                        and row["family"] == "static_clutter" and row["timeout"]):
                    static_timeouts.append((pose[0], progress, np.ptp(np.unwrap(source["pose"][mask:, 2]))))
            text, instant = [], row["elapsed_s"]
            if row["contact_events"]:
                event = row["contact_events"][0]
                text.append("接触 " + " / ".join(n or b for n, b in zip(event["pair"], event["bodies"])))
                instant = event["physics_time_s"]
            for key, name in (("boundary", "越界"), ("tilt", "倾斜"), ("fallen", "跌倒"), ("timeout", "超时")):
                if row[key]:
                    text.append(name)
            source = Path(row["source"]).resolve().as_posix()
            lines.append(
                f"| {row['preset']} | {row['case']} | {'；'.join(text) or '未安全通过'} | {instant:.2f} | "
                f"{row['min_clearance_m']:.3f} | {', '.join(f'{v:.3f}' for v in pose)} | {progress:.3f} | "
                f"[NPZ]({source}) |"
            )
        lines.append("")
    lines += ["## Go2-W", "",
              "| 方法 | 条件 | 起姿时刻或种子 | 事件 | 箱号 | 净空 m | 末位姿 m, rad | 轨迹 |",
              "|---|---|---|---|---:|---:|---|---|"]
    for row in field["episodes"]:
        if row["passed"]:
            continue
        start = f"{row['start_s']:.2f} s" if "start_s" in row else str(row.get("seed", "单障碍"))
        lines.append(
            f"| {row['method']} | {row.get('layout', row['task'])} | {start} | {row['outcome']} | "
            f"{row['overlap_obstacle'] or '—'} | {row['min_axis_gap_m']:.3f} | "
            f"{', '.join(f'{v:.3f}' for v in row['end_pose'])} | [NPZ]({Path(row['trajectory']).resolve().as_posix()}) |"
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return static_timeouts


def results_table(table):
    lines = [
        "| 方法 | 安全通过 [95% CI] | 种子均值 ± SD | 接触 [95% CI] | 超时 [95% CI] | 平均通过时间 s | "
        "平均最低净空 m | 决策 ms | 参数 |",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for method, data in table["methods"].items():
        p = data["safe_pass"]
        spread = f"{100*p['seed_mean']:.1f} ± {100*p['seed_sd']:.1f}%" if p.get("seed_sd") is not None else "—"
        lines.append(
            f"| {method} | {ratio(p)} | {spread} | {ratio(data['contact'])} | {ratio(data['timeout'])} | "
            f"{number(data['mean_success_time_s'], 2)} | {number(data['mean_episode_min_clearance_m'])} | "
            f"{number(data['mean_decision_ms'])} | {data['params']:,} |"
        )
    return lines


def paired_table(tests):
    lines = [
        "| 对照 | 仅主方法通过 / 仅对照通过 | McNemar p | Holm p | 通过时间 p (n) | "
        "最低净空 p (n) | 决策延迟 p (n) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, row in tests.items():
        m = row["mcnemar"]
        w = row["wilcoxon"]
        values = [f"{probability(w[k]['p'])} ({w[k]['n']})"
                  for k in ("completion_time_s", "min_clearance_m", "decision_ms")]
        lines.append(f"| {method} | {m['ours_only']} / {m['other_only']} | {probability(m['p'])} | "
                     f"{probability(m.get('p_holm'))} | {' | '.join(values)} |")
    return lines


def build_report(main, ablations, field, curves, pilot, isolated, logs, source, output, failure_path, static_timeouts):
    ours = main["methods"]["flynav_core"]
    mppi = main["methods"]["astar_dynamic_mppi"]
    pilot_counts = {
        method: rate(row["passed"], row["n"]) for method, row in pilot["summary"].items()
        if method.startswith("flynav_core_s")
    }
    f4 = "returning_and_rear"
    core_field = field["methods"]["flynav_core"]["tasks"]
    comparisons = main["paired_by_training_seed"]["101"]
    clamp = ablations["paired_vs_full"]["core_global_clamp"]["mcnemar"]
    keys = ("v37", "gru_matched", "gru_large", "astar_dwa")
    statistical = all(comparisons[k]["mcnemar"]["p_holm"] < 0.05 and
                      comparisons[k]["mcnemar"]["ours_only"] > comparisons[k]["mcnemar"]["other_only"] for k in keys)
    statistical &= clamp["p_holm"] < 0.05 and clamp["ours_only"] > clamp["other_only"]
    pass_field = core_field["four_obstacles"]["safe_pass"]["count"]
    ratio_latency = mppi["mean_decision_ms"] / ours["mean_decision_ms"]
    checks = [
        ("部署参数 < 2,500", ours["params"] < 2500, str(ours["params"])),
        ("单线程单拍 < 1.5 ms", isolated["mean_ms"] < 1.5, f"{isolated['mean_ms']:.3f} ms"),
        ("pilot24 种子 101 ≥ 23/24", pilot_counts["flynav_core_s101"]["count"] >= 23, ratio(pilot_counts["flynav_core_s101"])),
        ("Held-Out 对 v37、两个 GRU、DWA、全局降速显著优越", statistical, "种子 101 的配对 Holm 结果"),
        ("Held-Out 平均通过率 ≥ MPPI 384", ours["safe_pass"]["rate"] >= mppi["safe_pass"]["rate"],
         f"{100*ours['safe_pass']['rate']:.1f}% / {100*mppi['safe_pass']['rate']:.1f}%"),
        ("F4 平均通过率 > MPPI 384", ours["by_family"][f4]["safe_pass"]["rate"] > mppi["by_family"][f4]["safe_pass"]["rate"],
         f"{100*ours['by_family'][f4]['safe_pass']['rate']:.1f}% / {100*mppi['by_family'][f4]['safe_pass']['rate']:.1f}%"),
        ("闭环决策延迟相对 MPPI 384 ≥ 10 倍", ratio_latency >= 10,
         f"{ratio_latency:.2f} 倍，六进程内按决策拍计时"),
        ("Go2-W 四障碍纯神经 ≥ 10/11", pass_field >= 10, ratio(core_field["four_obstacles"]["safe_pass"])),
        ("Go2-W 单障碍稳定回线", bool(core_field["single_obstacle_rejoin"]["safe_pass"]["count"]),
         ratio(core_field["single_obstacle_rejoin"]["safe_pass"])),
    ]
    lines = ["# MaleCNS 论文实验审计", "", "## 验收结果", "",
             "| 项目 | 结果 | 实测 |", "|---|---|---|"]
    lines += [f"| {name} | {'通过' if flag else '未达标'} | {actual} |" for name, flag, actual in checks]
    full = ablations["methods"]["flynav_core_s101"]
    compressed = ablations["methods"]["core_unit_population"]
    unit_test = ablations["paired_vs_full"]["core_unit_population"]["mcnemar"]
    initial_val = [r["pass_rate"] for r in curves["rows"] if r["method"] == "flynav_core" and r["round"] == 0]
    last_round = max(r["round"] for r in curves["rows"])
    final_val = [r["pass_rate"] for r in curves["rows"] if r["method"] == "flynav_core" and r["round"] == last_round]
    lines += [
        "", f"初始重叠条件独立保留。逐回合事件和位姿见[失败索引]({failure_path.resolve().as_posix()})。",
        f"单拍计时使用 {isolated['n']} 个物理回合采样观测。串行物理闭环内的策略均值为 "
        f"{isolated['physical_serial_policy_mean_ms']:.3f} ms。",
        "", "## 机制证据", "",
        f"方向群体预压缩在同一批回合上的通过率为 {ratio(compressed['safe_pass'])}，"
        f"完整策略为 {ratio(full['safe_pass'])}，Holm 校正后的 McNemar p={probability(unit_test['p_holm'])}。"
        f"竞争墙子集分别通过 {ratio(compressed['by_family']['competing_walls']['safe_pass'])} 和 "
        f"{ratio(full['by_family']['competing_walls']['safe_pass'])}。",
        f"全局降速对照通过 {ratio(ablations['methods']['core_global_clamp']['safe_pass'])}，"
        f"与完整策略的配对 McNemar p={probability(clamp['p'])}。"
        f"从零初始化的 FlyNavCore 在固定验证集上的种子平均通过率从 {100*np.mean(initial_val):.1f}%"
        f" 变为 {100*np.mean(final_val):.1f}%。",
        "", "## 训练与验证", "",
        "三个训练种子各自使用独立初始化和场景随机流。同一训练种子下，三种模型复用课程、奖励和预算。"
        "容量模型复用种子 101。训练由截断 BPTT 与各阶段末尾的 recurrent PPO 组成。",
        "",
        "| 方法 | 种子 | 环境步 | 优化步 | 验证初始通过 | 验证最终通过 | 最终接触 |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for method, seed in sorted({(r["method"], r["seed"]) for r in curves["rows"]}):
        rows = [r for r in curves["rows"] if (r["method"], r["seed"]) == (method, seed)]
        first, last = min(rows, key=lambda r: r["round"]), max(rows, key=lambda r: r["round"])
        lines.append(f"| {method} | {seed} | {last['environment_steps']:,} | {last['optimizer_steps']:,} | "
                     f"{ratio(rate(first['passed'], first['n']))} | {ratio(rate(last['passed'], last['n']))} | "
                     f"{ratio(rate(last['contacts'], last['n']))} |")
    lines += ["", "## Table 1　Held-Out 主比较", "", *results_table(main), "",
              "每个训练种子 100 回合。50 个基础布局各有两个镜像，三个训练种子复用相同布局。"
              "Wilson 区间按回合计数展示，种子标准差另列。通过时间检验使用双方都安全通过的回合。",
              "", "| 家族 | FlyNavCore [95% CI] | MPPI 384 [95% CI] | v37 [95% CI] |",
              "|---|---|---|---|"]
    for family in FAMILIES:
        lines.append(f"| {family} | {ratio(ours['by_family'][family]['safe_pass'])} | "
                     f"{ratio(mppi['by_family'][family]['safe_pass'])} | "
                     f"{ratio(main['methods']['v37']['by_family'][family]['safe_pass'])} |")
    if static_timeouts:
        location, progress, yaw_span = np.median(static_timeouts, axis=0)
        lines += ["", f"种子 101 在错位窄缝家族的 {len(static_timeouts)} 个超时回合中，"
                  f"末端位置中位数为 x={location:.2f} m。末五秒前进位移中位数为 {progress:.2f} m，"
                  f"偏航变化范围中位数为 {yaw_span:.2f} rad。转向持续发生，前进进展停滞。"]
    lines += [
              "", "### 种子 101 配对检验", "", *paired_table(comparisons), "",
              "### F4 与 MPPI 384", ""]
    lines += paired_table(main["f4_mppi_by_training_seed"])
    lines += ["", "## Table 2　结构与容量消融", "", *results_table(ablations), "",
              *paired_table(ablations["paired_vs_full"]), "", "## Table 3　Go2-W 离线评测", "",
              "| 方法 | 部署参数 | 四障碍 [95% CI] | 四障碍最差净空 m | 遮挡噪声 [95% CI] | 单障碍回线 [95% CI] | 决策 ms |",
              "|---|---:|---|---:|---|---|---:|"]
    for method, data in field["methods"].items():
        tasks = data["tasks"]
        base = tasks["four_obstacles"]
        lines.append(
            f"| {method} | {data['params']:,} | {ratio(base['safe_pass'])} | {base['min_gap_m']:.3f} | "
            f"{ratio(tasks['four_obstacles_noisy']['safe_pass'])} | {ratio(tasks['single_obstacle_rejoin']['safe_pass'])} | "
            f"{number(base['mean_decision_ms'])} |"
        )
    mppi64 = main["methods"]["astar_dynamic_mppi_64"]["decisions_over_100_ms"]
    lines += ["", f"MPPI 64 的 100 ms 决策超时统计为 {ratio(mppi64)}。"]
    pure = [r for r in field["episodes"] if r["method"] == "flynav_core"]
    close_start = [r for r in pure if 20.5 < r.get("start_s", -1) < 21.5]
    turn_contact = sum(r["outcome"] == "overlap" and r["overlap_obstacle"] == 3 for r in close_start)
    wide = next(r for r in pure if r.get("layout") == "wide" and r.get("start_s") == 0.0)
    loop = next(r for r in pure if r["task"] == "single_obstacle_rejoin")
    with np.load(wide["trajectory"]) as trace:
        tail_shortfall = -trace["clearance"][-1, 3]
    lines += [
        "", "### 纯神经失效条件", "",
        f"约 21 秒的四种重启条件中，{turn_contact}/{len(close_start)} 条轨迹与第三个障碍几何交叠。"
        f"宽轮廓从起点开始的回合停止在距尾部清场 {tail_shortfall:.3f} m 处。"
        f"单障碍在 {number(loop['whole_body_pass_s'], 2)} s 清场，末端横向偏差为 "
        f"{abs(loop['end_pose'][1]):.3f} m，未满足稳定回线条件。",
    ]
    lines += ["", "11 个有效条件来自三个重启位姿与四种观测或轮廓条件。每个方法在每个条件重置其递归状态。"
              "真实输入回放和运动学闭环的轨迹都有记录。", "",
              "## 校验输出", ""]
    for log in logs:
        lines += [f"### {log.stem}", "", "```text", log.read_text(encoding="utf-8-sig").rstrip(), "```", ""]
    lines += ["## 审计文件", ""]
    for path in source:
        lines.append(f"- [{path.name}]({path.resolve().as_posix()})")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    r, e = args.run, args.evidence
    bench_path, pilot_path = r / "heldout100/benchmark_summary.json", r / "pilot24/benchmark_summary.json"
    field_path, curve_path = e / "table3_go2w_pure_neural.json", e / "learning_curves.json"
    main_path, ablation_path = e / "table1_main.json", e / "table2_ablations.json"
    bench, pilot, field = read(bench_path), read(pilot_path), read(field_path)
    failures = r / "failure_cases.md"
    static_timeouts = failure_appendix(bench, pilot, field, failures)
    module = Path(__file__).resolve().parent
    files = [
        *(module / f"{name}.py" for name in ("flynav_core", "gru_navigation", "train_e2e",
          "eval_go2w_pure_neural", "paper_benchmark", "paper_figures")),
        module.parent / "tests/test_flynav_core.py", module / "models/flynav_core",
        main_path, ablation_path, field_path, curve_path, bench_path, pilot_path, r / "learning_curves.json",
        r / "learned_gains.json", r / "cpu_latency.json", r / "validation_manifest.json",
        *sorted((r / "figures").glob("fig_*.png")),
    ]
    build_report(read(main_path), read(ablation_path), field, read(curve_path), pilot,
                 read(r / "cpu_latency.json"), sorted((r / "acceptance").glob("*.txt")),
                 files,
                 r / "audit.md", failures, static_timeouts)


if __name__ == "__main__":
    main()
