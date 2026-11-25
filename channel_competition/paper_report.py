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


def failure_appendix(bench, pilot, field, output, supplementary=()):
    lines = ["# 闭环失败索引", "", "MuJoCo 接触归到首个实际碰撞几何对。超时行记录末段进展和姿态。",
             "Go2-W 记录重建轮廓上的几何交叠和边界事件。", ""]
    static_timeouts = []
    for label, data in ((bench["suite"], bench), (pilot["suite"], pilot), *supplementary):
        lines += [f"## {label}", "",
                  "| 方法 | 场景 | 事件 | 时刻 s | 净空 m | 末位姿 m, rad | 末 5 s 前进 x m | 轨迹 |",
                  "|---|---|---|---:|---:|---|---:|---|"]
        for row in data["episodes"]:
            if row["safe_completed"]:
                continue
            with np.load(row["source"]) as source:
                pose = source["pose"][-1]
                mask = int(np.searchsorted(source["time"], source["time"][-1] - 5.0))
                progress = pose[0] - source["pose"][mask, 0]
                if (label == "heldout100" and row["preset"] == "flynav_core_s101"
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
              "| 方法 | 协议与条件 | 起姿与噪声种子 | 事件 | 箱号 | 起始净空 m | 最低净空 m | 末 0.5 s 平均指令 m/s, rad/s | 末位姿 m, rad | 轨迹 |",
              "|---|---|---|---|---:|---:|---:|---|---|---|"]
    for row in field["episodes"]:
        if row["passed"]:
            continue
        with np.load(row["trajectory"]) as trajectory:
            commands = trajectory["command"][-5:]
            last = ", ".join(f"{v:.3f}" for v in commands.mean(0)) if commands.size else "—"
        start = "，".join([*([f"{row['start_s']:.2f} s"] if "start_s" in row else []),
                          *([f"seed {row['seed']}"] if row.get("seed") else [])]) or "单障碍"
        lines.append(
            f"| {row['method']} | {row['task']} {row.get('layout', '')} | {start} | {row['outcome']} | "
            f"{row['overlap_obstacle'] or '—'} | {row['initial_gap_m']:.3f} | {row['min_axis_gap_m']:.3f} | {last} | "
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
        latency = "serial_decision_ms" if "serial_decision_ms" in w else "decision_ms"
        values = [f"{probability(w[k]['p'])} ({w[k]['n']})"
                  for k in ("completion_time_s", "min_clearance_m", latency)]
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
    keys = ("v37", "gru_matched", "gru_large", "astar_dwa", "apf")
    statistical = all(comparisons[k]["mcnemar"]["p_holm"] < 0.05 and
                      comparisons[k]["mcnemar"]["ours_only"] > comparisons[k]["mcnemar"]["other_only"] for k in keys)
    statistical &= clamp["p_holm"] < 0.05 and clamp["ours_only"] > clamp["other_only"]
    pass_field = core_field["four_obstacles"]["safe_pass"]["count"]
    ratio_latency = mppi["mean_decision_ms"] / ours["mean_decision_ms"]
    serial = isolated.get("methods")
    tick = serial["flynav_core"]["policy_only"] if serial else isolated
    checks = [
        ("部署参数 < 2,500", ours["params"] < 2500, str(ours["params"])),
        ("单线程单拍 < 1.5 ms", tick["mean_ms"] < 1.5, f"{tick['mean_ms']:.3f} ms"),
        ("含因果编码的完整决策 < 2.2 ms", ours["mean_decision_ms"] < 2.2, f"{ours['mean_decision_ms']:.3f} ms"),
        ("pilot24 种子 101 ≥ 23/24", pilot_counts["flynav_core_s101"]["count"] >= 23, ratio(pilot_counts["flynav_core_s101"])),
        ("Held-Out 对 v37、两个 GRU、DWA、APF、全局降速显著优越", statistical, "种子 101 的配对 Holm 结果"),
        ("Held-Out 平均通过率 ≥ MPPI 384", ours["safe_pass"]["rate"] >= mppi["safe_pass"]["rate"],
         f"{100*ours['safe_pass']['rate']:.1f}% / {100*mppi['safe_pass']['rate']:.1f}%"),
        ("F4 平均通过率 > MPPI 384", ours["by_family"][f4]["safe_pass"]["rate"] > mppi["by_family"][f4]["safe_pass"]["rate"],
         f"{100*ours['by_family'][f4]['safe_pass']['rate']:.1f}% / {100*mppi['by_family'][f4]['safe_pass']['rate']:.1f}%"),
        ("闭环决策延迟相对 MPPI 384 ≥ 20 倍", ratio_latency >= 20,
         f"{ratio_latency:.2f} 倍"),
        ("历史诊断 · 冷启动与短出口 ≥ 10/11", pass_field >= 10, ratio(core_field["four_obstacles"]["safe_pass"])),
        ("历史诊断 · 原边界遮挡噪声 ≥ 7/8", core_field["four_obstacles_noisy"]["safe_pass"]["count"] >= 7,
         ratio(core_field["four_obstacles_noisy"]["safe_pass"])),
        ("Go2-W 单障碍稳定回线", bool(core_field["single_obstacle_rejoin"]["safe_pass"]["count"]),
         ratio(core_field["single_obstacle_rejoin"]["safe_pass"])),
    ]
    pooled = main.get("paired_pooled_across_seeds", {})
    for comparator, item in pooled.items():
        result = item["mcnemar"]
        single_p = {s: group[comparator]["mcnemar"]["p_holm"] for s, group in main["paired_by_training_seed"].items()}
        pooled_win = result["ours_only"] > result["other_only"] and result["p_holm"] < .01
        checks.append((f"{comparator} 合并 Holm p < 0.01 且主种子 101 Holm p < 0.05",
                       pooled_win and single_p["101"] < .05,
                       f"合并 {probability(result['p_holm'])}，种子 101 为 {probability(single_p['101'])}"))
        checks.append((f"{comparator} 合并 Holm p < 0.01 且三个单种子均 < 0.05",
                       pooled_win and all(p < .05 for p in single_p.values()),
                       "、".join(probability(p) for p in single_p.values())))
    if serial:
        for label, family, threshold in (("总通过率", None, 0.82), ("静态杂波", "static_clutter", 0.8),
                                          ("竞争墙", "competing_walls", 0.95)):
            value = (ours if family is None else ours["by_family"][family])["safe_pass"]
            checks.append((f"{label} ≥ {threshold:.0%}", value["rate"] >= threshold, ratio(value)))
    if main["protocol"].get("protocol_round", 1) >= 3:
        for seed in (101, 202, 303):
            sequence = sorted((q for q in curves["rows"] if q["method"] == "flynav_core" and q["seed"] == seed),
                              key=lambda q: q["environment_steps"])
            first, last = sequence[0], sequence[-1]
            checks.append((f"种子 {seed} 验证通过率 ≥ 80% 或提高 20 个百分点",
                           last["pass_rate"] >= .8 or last["pass_rate"] - first["pass_rate"] >= .2-1e-9,
                           f"{first['passed']}/{first['n']} → {last['passed']}/{last['n']}"))
        for method, series in field["methods"].items():
            if method.startswith("flynav_core"):
                counts = [series["tasks"][task]["safe_pass"]["count"] for task in
                          ("four_obstacles", "four_obstacles_noisy", "single_obstacle_rejoin")]
                checks.append((f"{method} 历史冷启动、原边界噪声与回线",
                               counts[0] >= 10 and counts[1] >= 7 and counts[2] == 1,
                               f"{counts[0]}/11，{counts[1]}/8，{counts[2]}/1"))
                if "four_obstacles_causal_traverse" in series["tasks"]:
                    causal = series["tasks"]["four_obstacles_causal_traverse"]["safe_pass"]
                    checks.append((f"{method} 因果穿越 ≥ 10/11 且单障碍回线 1/1",
                                   causal["count"] >= 10 and counts[2] == 1,
                                   f"{ratio(causal)}，回线 {counts[2]}/1"))
    lines = ["# MaleCNS 论文实验审计", ""]
    if "core_no_intent" in ablations["methods"]:
        new_count = ablations["methods"]["core_no_intent"]["safe_pass"]["n"]
        n = sum(r["safe_pass"]["n"] for r in main["methods"].values())
        n += sum(r["safe_pass"]["n"] for k,r in ablations["methods"].items() if k != "flynav_core_s101")
        lines += [f"Round 3.5 复用冻结权重和 {n-new_count:,} 条原始足式回合，新增 {new_count} 条去意图回合。"
                  f"正式物理总表含 {n:,} 条。共享权重的结构消融采用种子 101。"
                  "历史轮足协议与新增因果协议分别报告。", ""]
    lines += ["## 验收结果", "", "| 项目 | 结果 | 实测 |", "|---|---|---|"]
    lines += [f"| {name} | {'通过' if flag else '未达标'} | {actual} |" for name, flag, actual in checks]
    full = ablations["methods"]["flynav_core_s101"]
    compressed = ablations["methods"]["core_unit_population"]
    unit_test = ablations["paired_vs_full"]["core_unit_population"]["mcnemar"]
    initial_val = [r["pass_rate"] for r in curves["rows"] if r["method"] == "flynav_core" and r["round"] == 0]
    last_round = max(r["round"] for r in curves["rows"])
    final_val = [r["pass_rate"] for r in curves["rows"] if r["method"] == "flynav_core" and r["round"] == last_round]
    lines += [
        "", f"初始重叠条件独立保留。逐回合事件和位姿见[失败索引]({failure_path.resolve().as_posix()})。",
        f"策略单拍均值 {tick['mean_ms']:.3f} ms，样本数 {tick['n']}。",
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
        "容量模型复用种子 101。训练预算与检查点见下表。",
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
        lines += ["", f"种子 101 在静态杂波家族的 {len(static_timeouts)} 个超时回合中，"
                  f"末端位置中位数为 x={location:.2f} m。末五秒前进位移中位数为 {progress:.2f} m，"
                  f"偏航变化范围中位数为 {yaw_span:.2f} rad。"]
    for seed, tests in main["paired_by_training_seed"].items():
        timing = "共同 Pilot 布局的绑核串行决策时间" if seed == "101" else "并行评测中每布局的平均决策时间"
        lines += ["", f"### 种子 {seed} 配对检验", "", f"延迟列使用{timing}。", "", *paired_table(tests)]
    lines += ["", "### F4 与 MPPI 384", ""]
    lines += paired_table(main["f4_mppi_by_training_seed"])
    if pooled:
        lines += ["", "### 三种子 300 个逐场配对", "",
                  "按训练种子和场景联合配对。每个终点在两种 GRU 之间作 Holm 校正。"
                  "下列延迟来自 Held-Out 工作进程。", "", *paired_table(pooled), "",
                  "| 对照 | 通过时间 Holm p | 最小净空 Holm p | 决策延迟 Holm p |", "|---|---:|---:|---:|"]
        for name, item in pooled.items():
            w = item["wilcoxon"]
            lines.append(f"| {name} | " + " | ".join(probability(w[k]["p_holm"]) for k in
                         ("completion_time_s","min_clearance_m","decision_ms")) + " |")
        lines += ["", "### 按基础布局配对重抽", "",
                  "表中差值均为完整策略减对照，单位为百分点。每家族分层重抽 10 个基础布局，"
                  "同一布局内保留两侧镜像和全部训练种子。确定性基线每个场景只取一次。"
                  "双侧经验 p 基于零假设下居中的 10,000 次差值重抽，并使用加一修正。", "",
                  "| 对照 | 基础布局数 | 差值 | 95% CI | 99% CI | 经验 p |", "|---|---:|---:|---|---|---:|"]
        contrasts = main["layout_pair_bootstrap"]["paired_differences"]
        for name, item in [*contrasts.items(), ("F4 · MPPI 384", main["f4_mppi_pooled"])]:
            intervals = ["[%.1f, %.1f]" % tuple(100*x for x in item[k]) for k in ("ci95","ci99")]
            lines.append(f"| {name} | {item.get('base_layouts',50)} | {100*item['difference']:+.1f} | "
                         f"{intervals[0]} | {intervals[1]} | {probability(item['p_empirical'])} |")
    measured = isolated.get("paired_vs_core", {})
    if measured and "mirror_pairs" in isolated:
        lines += ["", "### 同核串行决策延迟的配对检验", "",
                  "每个场景取所有决策的均值，两侧镜像等权。差值是 FlyNavCore 减对照的中位数。"
                  "12 项按 Pilot24 基础条件分组，其中密集混合的两个条件使用同一地图的不同运动相位。", "",
                  "| 对照 | 24 场差值 ms | Wilcoxon p | 12 镜像对差值 ms | Wilcoxon p |",
                  "|---|---:|---:|---:|---:|"]
        for name, item in measured.items():
            a, b = item["all_24_layouts"], item["base_12_mirror_pairs"]
            lines.append(f"| {name} | {number(a['median_difference'])} | {probability(a['p'])} | "
                         f"{number(b['median_difference'])} | {probability(b['p'])} |")
    lines += ["", "## Table 2　结构与容量消融", "", *results_table(ablations), "",
              *paired_table(ablations["paired_vs_full"])]
    if "core_no_intent" in ablations["methods"]:
        def family_score(name, family):
            p = ablations["methods"][name]["by_family"][family]["safe_pass"]
            return f"{p['count']}/{p['n']}"
        variants = [("完整", "flynav_core_s101"), ("去意图", "core_no_intent"),
                    ("单位方向", "core_unit_population"), ("单时间尺度", "core_single_timescale")]
        lines += ["", "密集混合通过数为 " + "，".join(f"{label} {family_score(key, 'dense_mixed')}" for label,key in variants) + "。",
                  "竞争墙通过数为 " + "，".join(f"{label} {family_score(key, 'competing_walls')}" for label,key in variants[:2]) + "。"
                  "全局降速的总体配对差异通过多重校正。其余三项消融刻画家族差异，竞争墙结果未支持持续意图的必要性。"
                  "否决式写入与固定释放门的总体结果接近完整模型，现有检验未建立等效性。"]
        lines += ["", "密集混合中的时间尺度与意图属探索性子集，以下两项单独作 Holm 校正。", "",
                  *paired_table(ablations["dense_motor_and_intent_exploratory"])]
    lines += ["", "## Table 3　Go2-W 离线评测", "",
              "| 方法 | 部署参数 / 区域读出 | 因果穿越 | 预热接管 | 单障碍回线 | 历史冷启动 | 历史噪声 | 历史最差净空 m |",
              "|---|---:|---|---|---|---|---|---:|"]
    for method, data in field["methods"].items():
        tasks = data["tasks"]
        base = tasks["four_obstacles"]
        scores = [ratio(tasks[k]["safe_pass"]) if k in tasks else "—" for k in
                  ("four_obstacles_causal_traverse","four_obstacles_shadow_takeover","single_obstacle_rejoin",
                   "four_obstacles","four_obstacles_noisy")]
        lines.append(f"| {method} | {data['params']:,} / {data['region_readout_params']:,} | " +
                     " | ".join(scores) + f" | {base['min_gap_m']:.3f} |")
    if "four_obstacles_shadow_takeover" in core_field:
        lines += ["", "新协议按模拟位姿计算遮挡，噪声作用于观测。四个箱体与侧界固定，清场线后留出一车长加 0.31 m。"
                  "21 秒和 31.11 秒的接管按时间顺序消费真实历史帧至接管拍，保留策略、跟踪与执行延迟中的历史。"
                  "八个有效接管条件含三个从零出发的名义条件，与穿越表共享起点。宽轮廓 31.11 秒的初始重叠单列。"
                  "所有区间为按条件计数的 Wilson 95% CI。"]
    mppi64 = main["methods"]["astar_dynamic_mppi_64"]["decisions_over_100_ms"]
    lines += ["", f"MPPI 64 的 100 ms 决策超时统计为 {ratio(mppi64)}。"]
    pure = [r for r in field["episodes"] if r["method"] == "flynav_core"]
    for invalid in (row for row in pure if row["task"] == "four_obstacles" and row["outcome"] == "initial_overlap"):
        lines += ["", f"{invalid['layout']} 轮廓在 {invalid['start_s']:.2f} s 重启时，"
                  f"初始有符号净空为 {invalid['initial_gap_m']:.3f} m。此条件单列，四障碍通过率分母为 11。"]
    latest = max((row for row in pure if row.get("layout") == "recorded"), key=lambda row: row["start_s"])
    with np.load(latest["trajectory"]) as trace:
        reverse_m = np.trapezoid(np.maximum(-trace["twist"][:,0],0),trace["clearance"][:,0])
    lines += ["", f"主权重在 {latest['start_s']:.2f} s 的记录框重启中累计后退 {reverse_m:.3f} m，"
              f"末次事件为 {latest['outcome']}，最低净空 {latest['min_axis_gap_m']:.3f} m。"]
    close_start = [r for r in pure if r["task"] == "four_obstacles" and 20.5 < r.get("start_s", -1) < 21.5]
    turn_contact = sum(r["outcome"] == "overlap" and r["overlap_obstacle"] == 3 for r in close_start)
    wide = next(r for r in pure if r.get("layout") == "wide" and r.get("start_s") == 0.0)
    loop = next(r for r in pure if r["task"] == "single_obstacle_rejoin")
    with np.load(wide["trajectory"]) as trace:
        tail_shortfall = -trace["clearance"][-1, 3]
    lines += [
        "", "### 纯神经失效条件", "",
        f"约 21 秒的四种重启条件中，{turn_contact}/{len(close_start)} 条轨迹与第三个障碍几何交叠。"
        f"宽轮廓起点回合的尾部距清场线有符号余量为 {-tail_shortfall:.3f} m。"
        f"单障碍在 {number(loop['whole_body_pass_s'], 2)} s 清场，末端横向偏差为 "
        f"{abs(loop['end_pose'][1]):.3f} m，回合结果为 {loop['outcome']}。",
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
    supplementary = []
    if bench.get("protocol_round", 1) >= 3:
        names = ["pilot_s202", "pilot_s303"]
        for adapter in ("adapted", "contours", "coupled", "domain"):
            names.extend((f"heldout_{adapter}", f"pilot_{adapter}"))
        supplementary = [(name, read(r / name / "benchmark_summary.json")) for name in names]
    static_timeouts = failure_appendix(bench, pilot, field, failures, supplementary)
    module = Path(__file__).resolve().parent
    files = [
        *(module / f"{name}.py" for name in ("flynav_core", "gru_navigation", "train_e2e",
          "eval_go2w_pure_neural", "paper_benchmark", "paper_figures", "paper_proxy", "pose_potential",
          "paper_worlds", "paper_latency", "paper_statistics", "policy_runtime")),
        module.parent / "tests/test_flynav_core.py", module / "models/flynav_core",
        main_path, ablation_path, field_path, curve_path, bench_path, pilot_path, r / "learning_curves.json",
        r / "learned_gains.json", r / "cpu_latency.json", r / "validation_manifest.json",
        *sorted((r / "figures").glob("fig_*.png")),
    ]
    if bench.get("protocol_round", 1) >= 3:
        files.extend(sorted((module / "models/flynav_core/paper_v3").glob("*.pt")))
        files.extend(sorted((r / "figures").glob("fig_*.pdf")))
        files.extend(sorted((r / "figures").glob("fig_*.svg")))
        files.extend((r / "figures/mechanism_cases.json", r / "formal_neural.py", r / "physical_validation_endpoints.py"))
        if "core_no_intent" in bench["controllers"]:
            files.extend((r/"round35/original/heldout100/benchmark_summary.json", r/"round35/original/go2w_episodes.json",
                          r/"round35/field/go2w_episodes.json", r/"round35/finalize.py", r/"acceptance/round35.json"))
        else:
            files.append(r/"transfer_and_report.py")
    build_report(read(main_path), read(ablation_path), field, read(curve_path), pilot,
                 read(r / "cpu_latency.json"), sorted((r / "acceptance").glob("*.txt")),
                 files,
                 r / "audit.md", failures, static_timeouts)
    if bench.get("protocol_round", 1) >= 3:
        lines = ["", "## Round 3 验证卷与执行后端", "",
                 "三次验卷均保留全部 40 场。第一版替换短出口并将时限增至 54 秒，第二版拉开密集场景的纵向间距，"
                 "第三版将验证卷内非追近障碍的分段速度限制为 0.55 m/s。训练前按 MPPI 结果校准过验证卷，"
                 "正式测试仍使用单独的布局和速度分布。已发表过开发成绩的 Pilot24 属于回归集。", "",
                 "| 验卷 | MPPI 384 安全通过和 Wilson 95% CI | 接触 | 超时 |", "|---|---|---:|---:|"]
        for name in ("validation_mppi", "validation_spaced", "validation_moderate"):
            p = r/name/"benchmark_summary.json"
            row = read(p)["summary"]["astar_dynamic_mppi"]
            lines.append(f"| [{name}]({p.resolve().as_posix()}) | {ratio(rate(row['passed'], row['n']))} | "
                         f"{row['contacts']} | {row['timeouts']} |")
        lines += ["", "后方追近按 0.82 m/s 直行、0.20 s 起步滞后和 0.035 m 名义净空约束高速段的时长，"
                  "其后保留 0.30 s 的减速段。设计时在开发布局上检查过全局降速会引发追尾，之后固定参数运行正式测试。"
                  "这一子集测量特定的紧迫追尾条件。"
                  f"[开发轨迹测量]({(r/'development_rear_metrics.json').resolve().as_posix()})"]
        separation = read(r/"layout_separation.json")
        train_records = list(separation["main_training"].values())
        lines += ["", f"逐个比较所有障碍的中心、半尺寸、偏航角与运动节点，忽略对象排序和起姿。"
                  f"正式清单有 {separation['distinct_formal_geometries']} 种几何。三个训练种子复原的 "
                  f"{sum(x['layouts'] for x in train_records):,} 个训练布局中有 {sum(x['matches'] for x in train_records)} 个"
                  f"与正式几何完全一致。40 个验证布局中有 {separation['validation']['matches']} 个重复。"
                  f"[布局对照]({(r/'layout_separation.json').resolve().as_posix()})"]
        lines += ["", "训练使用 20% 的 Stage 0 预算、冻结的验证清单、Huber 价值损失、策略高斯动作探索和记录的意图创新。"
                  "固定预算末轮权重进入正式表。轮足适配依据独立合成场的清场数、接触和足式验证保留度选择。"
                  "较早轮次已反复诊断过 Go2-W 重启条件，迁移表的统计单位为条件。", "",
                  "| 网络与执行后端 | 策略均值 / p95 ms | 完整决策均值 / p95 ms |",
                  "|---|---:|---:|"]
        for name, row in read(r/"cpu_latency.json")["methods"].items():
            tick = row["policy_only"]
            action = f"{tick['mean_ms']:.3f} / {tick['p95_ms']:.3f}" if tick else "—"
            lines.append(f"| {name} · {row['backend']} | {action} | {row['mean_ms']:.3f} / {row['p95_ms']:.3f} |")
        lines += ["", "### 种子 101 前十轮 PPO", "",
                  "| 模型 | Huber 损失首轮 → 末轮 | KL 均值 | KL 在指定范围的轮数 | "
                  "裁剪比例均值 | 裁剪比例在指定范围的轮数 | 裁剪前梯度范数范围 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for model in ("flynav_core", "gru_matched", "gru_large"):
            history = [json.loads(line) for line in (r/"train"/model/"seed_101/ppo.jsonl").read_text().splitlines()][:10]
            kl = np.array([s["approx_kl"] for s in history])
            clip = np.array([s["clip_fraction"] for s in history])
            norms = [s["preclip_grad_norm"] for s in history]
            lines.append(f"| {model} | {history[0]['value_loss']:.2f} → {history[-1]['value_loss']:.2f} | "
                         f"{kl.mean():.4f} | {sum((kl>=.005)&(kl<=.04))}/10 | {clip.mean():.3f} | "
                         f"{sum((clip>=.02)&(clip<=.25))}/10 | {min(norms):.3f}–{max(norms):.3f} |")
        lines += ["", "### 轮足适配权重的足式复核", ""]
        for name, row in field["legged_transfer"].items():
            lines.append(f"- {name} 通过 {ratio(row['safe_pass'])}。[逐例结果]({Path(row['source']).as_posix()})")
        lines += ["", "### 部署结构与学得的让行增益", "",
                  "| 权重 | MRO | 状态数 | 部署参数 | 迟到增益 | 来源撤回增益 |", "|---|---|---:|---:|---:|---:|"]
        for name, entry in read(r/"learned_gains.json").items():
            lines.append(f"| {name} | {' → '.join(entry['mro'])} | {entry['recurrent_tensors']} | "
                         f"{entry['parameters']} | {entry['late_yield_gain']:.3f} | {entry['withdrawal_gain']:.3f} |")
        efficiency = read(curve_path).get("paired_sample_efficiency", {}).get("tests", {})
        physical = read(curve_path)["physical_validation40"]
        lines += ["", "### 固定验证布局的 MuJoCo 起末检查", "",
                  "与 MPPI 384 的验卷共用 40 个布局和物理终止条件。种子 101 的三种策略有训练前后配对，"
                  "另外六个最终权重按同一标准评测。", "",
                  "| 策略 | 训练前通过 [95% CI] | 训练后通过 [95% CI] | 训练后接触 [95% CI] | 起末配对 Holm p |",
                  "|---|---|---|---|---:|"]
        for name, row in sorted(physical["methods"].items()):
            initial = ratio(row["initial"]["safe_pass"]) if "initial" in row else "—"
            test = physical["paired_final_vs_initial"].get(name)
            p = probability(test["mcnemar"]["p_holm"]) if test else "—"
            lines.append(f"| {name} | {initial} | {ratio(row['final']['safe_pass'])} | "
                         f"{ratio(row['final']['contact'])} | {p} |")
        lines += ["", "### 固定预算内的样本效率", "",
                  "对每个验证场景按环境步数积分安全通过曲线，再除以总预算。每个训练种子对两种 GRU 作配对符号秩检验，"
                  "六次比较共同作 Holm 校正。镜像场景相关。", "",
                  "| 对照 | FlyNavCore 平均面积 | 对照平均面积 | 配对 p | Holm p |", "|---|---:|---:|---:|---:|"]
        for name, test in efficiency.items():
            lines.append(f"| {name} | {test['core_mean_auc']:.3f} | {test['comparator_mean_auc']:.3f} | "
                         f"{probability(test['p'])} | {probability(test['p_holm'])} |")
        lines += ["", "### 对称竞争与来源撤回的配对子集", "",
                  "本清单的 symmetric_wall 与 competing_walls 覆盖同一组 20 场。两行用于按形态与家族查阅。", "",
                  *paired_table(read(ablation_path)["mechanism_subgroups"])]
        lines += ["", "单位方向消融在施加侧向意图前压缩视网膜、目标和开口的合成分布，"
                  "方向协方差输出为零。它仍收到相同的开口信息与持续意图。"
                  "竞争墙的配对结果衡量在这些感知和意图信号均可用时，保留群体形状对安全通过的贡献。"]
        clustered = read(main_path)["layout_pair_bootstrap"]
        interval = clustered["safe_pass95"]["flynav_core"]
        lines += ["", f"在每个家族内按基础布局重抽，并保留镜像和三个训练种子的配对关系。"
                  f"{clustered['replicates']:,} 次重抽得到 FlyNavCore 通过率区间 "
                  f"[{100*interval[0]:.1f}, {100*interval[1]:.1f}]%。此区间反映固定训练种子下的布局差异。"]
        feasible = read(main_path)["observed_layout_feasibility"]
        available = feasible["passed_by_some_controller"]
        lines += ["", f"在 {available['n']} 个正式场景中，{available['count']} 个至少有一种受测方法从起点安全清场。"
                  "主表 JSON 按场景列出成功方法与轨迹。"]
        if feasible["without_witness"]:
            lines.append("全部方法均未通过的场景为 " + "、".join(feasible["without_witness"]) + "。")
        selection = read(r/"figures/mechanism_cases.json")
        lines += ["", "机制图按实际场景事件筛选。"]
        for pattern, example in selection["selected"].items():
            eligible = len(selection[pattern])
            lines.append(f"- {pattern} 有 {eligible} 个满足条件的回合，图中采用 {example['case']}，对照为 {example['baseline']}。")
        qa = r / "figure_qa/figure_formats.json"
        if qa.is_file():
            lines += ["", f"五张正式图均有 300 DPI PNG、PDF 和 SVG。"
                      f"[像素尺寸和 PDF 渲染预览]({qa.resolve().as_posix()})"]
        contours = read(r/"wheel_recorded_contours.json")
        third = next(row for row in contours if row["object"] == 3)
        lines += ["", f"四障碍记录共有 {third['frame_count']} 帧。按观测框中心距第三个重建障碍中心小于 0.45 m 匹配，"
                  f"有 {third['center_matches']} 帧符合，观测框与重建框的面积比中位数为 "
                  f"{third['observed_area_ratio_p10_p50_p90'][1]:.3f}。该差异描述传感输入与碰撞判据之间的几何偏差。"
                  f"[逐障碍分位数]({(r/'wheel_recorded_contours.json').resolve().as_posix()})"]
        wide = read(r/"wide_exit_geometry.json")[0]
        lines += ["", f"宽轮廓的清场线到前边界只有 {wide['runway_m']:.2f} m。根据矩形车身在场地纵轴上的投影，"
                  f"要让车头、车尾同时进入这段空间，长轴与路线的锐角必须大于 {wide['minimum_axial_heading_deg']:.1f}°。"
                  f"第一轮适配从起点进入时，最终角度为 {wide['final_axial_heading_deg']:.1f}°，"
                  f"车尾还差 {wide['tail_shortfall_m']:.3f} m。"
                  f"[两个超时条件的轨迹测量]({(r/'wide_exit_geometry.json').resolve().as_posix()})"]
        reach = read(r/"wide_exit_feasibility.json")
        lines += ["", f"从这两个实测停止位姿出发，独立的静态几何检查都找到了车尾越过清场线 7 mm 的连续延拓。"
                  f"按两起点顺序，障碍和场界的全程净空下界分别是 "
                  f"{1000*reach[0]['continuous_clearance_lower_bound_m']:.1f} 和 "
                  f"{1000*reach[1]['continuous_clearance_lower_bound_m']:.1f} mm。两次超时均计入策略失败。"
                  f"[末姿可达性测量]({(r/'wide_exit_feasibility.json').resolve().as_posix()})"]
        posture = next(v for v in read(r/"wheel_posture_geometry.json") if v["layout"] == "lock")["trace"][0]
        lines += ["", f"用正常现场接口重放部分轮廓适配权重的贴墙重启，命令与原轨迹逐拍一致。"
                  f"在锁定轮廓的起始帧，前移和后移探测分别为 {1000*posture['forward']:.1f}、"
                  f"{1000*posture['reverse']:.1f} mm，前移左转和前移右转分别为 {1000*posture['fore_left']:.1f}、"
                  f"{1000*posture['fore_right']:.1f} mm。后续 bilateral_sweep 轮足对照在左右群体内先计算净空损失，"
                  "再合成纵动与转向，复用原有增益，并在独立合成布局上继续 PPO。"
                  f"[姿态受体与实际指令]({(r/'wheel_posture_geometry.json').resolve().as_posix()})"]
        lines += ["", "### 四障碍记录框与重建碰撞框", "",
                  "对种子 101 主权重的记录框重放，在实际发生几何交叠前复核收到的包。最后一列是末次检测框中心距撞到的重建障碍中心的最小距离。", "",
                  "| 起姿 s | 接触时刻 s | 障碍 | 0.40 m 内匹配帧 / 全部帧 | 最后中心差 m |",
                  "|---:|---:|---:|---:|---:|"]
        for event in read(r/"field_recorded_contact_geometry.json"):
            if event["method"] == "flynav_core" and "field_core_final" in event["episode"]:
                lines.append(f"| {event['start_s']:.2f} | {event['elapsed_s']:.2f} | {event['collision_obstacle']} | "
                             f"{event['ticks_with_center_within_0_4m']}/{event['total_ticks']} | "
                             f"{number(event['nearest_observed_center_offset_m'])} |")
        lines += ["", "轮足适配先后检验短出口 PPO、部分可见轮廓和姿态势能、双侧转向净空、扩大轮足训练分布。"
                  "最后一项在独立程序化布局上随机采样整个半周的矩形朝向，并在三分之一的轮足场景提供完整无噪声框。"
                  "四障碍记录在开发过程中反复用于诊断。这些结果衡量同一组迁移条件上的表现。", "",
                  "| 轮足适配 | 追加训练步 | 选中轮次 | 选中轮足合成验证 | 同轮足式代理验证 |",
                  "|---|---:|---:|---|---|"]
        import torch
        for folder, name in (("egress", "egress"), ("contour_training", "contours"),
                             ("coupled_training", "coupled"), ("domain_training", "domain")):
            payload = torch.load(r/folder/"selected.pt", map_location="cpu", weights_only=True)
            info = payload["training"]["egress_adaptation"]
            point = next(v for v in read(r/folder/"field_learning_curve.json") if v["round"] == info["selected_round"])
            foot = point["legged"]
            lines.append(f"| {name} | {info['environment_steps']:,} | {info['selected_round']} | "
                         f"{ratio(rate(point['passed'],point['n']))} | {ratio(rate(foot['passed'],foot['n']))} |")
        with (r/"audit.md").open("a", encoding="utf-8") as stream:
            stream.write("\n".join(lines)+"\n")
        prior = read(r/"go2w_prior_failures.json")
        with failures.open("a", encoding="utf-8") as stream:
            stream.write("\n## Round 2 六个失败条件的轨迹复核\n\n")
            stream.write("| 条件 | 重启 s | 事件 | 净空 mm | 累计倒退 m | 最终车尾相对清场线 m |\n"
                         "|---|---:|---|---:|---:|---:|\n")
            for j in prior:
                stream.write(f"| {j['layout']} | {j['start_s']:.2f} | {j['outcome']} | "
                             f"{1000*j['min_axis_gap_m']:.2f} | {j['reverse_travel_m']:.3f} | {j['finish_margin_m']:.3f} |\n")


if __name__ == "__main__":
    main()
