"""Read-only pilot figures and report from actual saved training/test records."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def table(frame, columns):
    lines = ["| " + " | ".join(columns) + " |", "|"+"---|"*len(columns)]
    for _, row in frame.iterrows():
        lines.append("| "+" | ".join(f"{row[c]:.5f}" if isinstance(row[c], (float, np.floating)) else str(row[c]) for c in columns)+" |")
    return "\n".join(lines)


def analyze(out):
    dest = out/"confirmation"
    summary = pd.read_csv(dest/"summary.csv")
    frame = pd.read_csv(dest/"metrics.csv")
    history = pd.read_csv(out/"training.csv")
    models = json.loads((out/"models.json").read_text(encoding="utf-8"))
    frozen = json.loads((out/"frozen.json").read_text(encoding="utf-8"))
    trained = [m["kind"] for m in models]
    candidate = "roles_only" if "roles_only" in trained else "recruit"
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, kind in enumerate(dict.fromkeys(trained)):
        subset = history[history.controller.str.replace(r"_\d+$", "", regex=True) == kind]
        grouped = subset.dropna(subset=["dev_objective"]).groupby("step").dev_objective.mean()
        axes[0].plot(grouped.index, grouped.values, label=kind, color=colors(i))
        for ax, split in zip(axes[1:], ["id", "ood"]):
            row = summary[(summary.kind == kind) & (summary.split == split)].iloc[0]
            ax.scatter(row.heading_MAE, row.speed_MAE, color=colors(i), s=40)
            ax.annotate(kind, (row.heading_MAE, row.speed_MAE), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax.set(title=f"{split.upper()}: joint task", xlabel="Heading MAE (rad)", ylabel="Speed MAE (m/s)")
    axes[0].set(title="Development learning curves (two seeds)", xlabel="Optimizer updates", ylabel="Objective")
    axes[0].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(dest/"learning_and_test.png", dpi=170)
    plt.close(fig)

    # A prespecified example: first ID world and first optimization seed, not best.
    seed = min(m["seed"] for m in models)
    w = torch.load(dest/"id_worlds.pt", weights_only=False)
    tr = np.load(dest/f"id_{candidate}_{seed}.npz")
    dt = frozen["config"]["dt"]
    time = np.arange(len(tr["body"]))*dt
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    body = tr["body"][:, 0]
    axes[0, 0].plot(body[:, 0], body[:, 1]); axes[0, 0].axis("equal")
    axes[0, 0].set(title="First ID world: body trajectory", xlabel="x (m)", ylabel="y (m)")
    axes[0, 1].plot(time, w["target"][:, 0], "k--", label="target")
    axes[0, 1].plot(time, body[:, 2], label="heading"); axes[0, 1].legend()
    axes[0, 1].set(title="Heading (rad)")
    axes[0, 2].plot(time, w["speed"][:, 0], "k--", label="target")
    axes[0, 2].plot(time, body[:, 3], label="forward speed"); axes[0, 2].legend()
    axes[0, 2].set(title="Speed (m/s)")
    axes[1, 0].plot(time, tr["q"][:, 0]); axes[1, 0].set(title="Six foot positions (body frame, m)")
    for j, label in enumerate(["S: anterior shortening", "P: endpoint extension"]):
        ax = axes[1, j+1]
        im = ax.imshow(tr["activity"][:, 0, :, j].T, aspect="auto", origin="lower", extent=[0, time[-1], -.5, 5.5], vmin=0., vmax=1.)
        ax.set(title=label, xlabel="Time (s)", yticks=range(6), yticklabels=["LF", "LM", "LH", "RF", "RM", "RH"])
        fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(dest/"first_world_mechanism.png", dpi=170); plt.close(fig)

    # A top-down schematic from saved states; it is not a 3-D renderer or real video.
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_aspect("equal")
    ax.set(xlim=(body[:, 0].min()-.35, body[:, 0].max()+.35), ylim=(body[:, 1].min()-.35, body[:, 1].max()+.35), xlabel="x (m)", ylabel="y (m)")
    ax.plot(body[:, 0], body[:, 1], color="lightgray")
    outline, = ax.plot([], [], "k-")
    feet = ax.scatter([], [], s=35)
    segments = [ax.plot([], [], color="gray")[0] for _ in range(6)]
    text = ax.set_title("")
    xleg = np.array([.16, 0, -.16, .16, 0, -.16])
    yleg = np.array([.12, .12, .12, -.12, -.12, -.12])
    polygon = np.array([[.18, .08], [.18, -.08], [-.18, -.08], [-.18, .08], [.18, .08]])
    def update(index):
        x, y, theta = body[index, :3]
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        xy = np.array([x, y])
        poly = polygon@rotation.T+xy
        outline.set_data(poly[:, 0], poly[:, 1])
        hip = np.column_stack([xleg, yleg*.55])@rotation.T+xy
        foot = np.column_stack([xleg+tr["q"][index, 0], yleg])@rotation.T+xy
        feet.set_offsets(foot)
        phase = float(w["phase0"][0])+np.array([0, np.pi, 0, np.pi, 0, np.pi])+2*np.pi*float(w["frequency"][0])*time[index]
        feet.set_color(np.where((np.sin(phase) >= 0)[:, None], np.array([[.2, .5, .8, 1.]]), np.array([[.8, .5, .2, 1.]])))
        for i, line in enumerate(segments):
            line.set_data([hip[i, 0], foot[i, 0]], [hip[i, 1], foot[i, 1]])
        text.set_text(f"Reduced planar simulation | t={time[index]:.2f}s")
        return [outline, feet, text, *segments]
    animation = FuncAnimation(fig, update, frames=range(0, len(time), 5), interval=100)
    animation.save(dest/"first_world_planar.gif", writer=PillowWriter(fps=10))
    plt.close(fig)

    # Task-level recruitment descriptions; no causal interpretation from correlations.
    recruitment = []
    for entry in [m for m in models if m["kind"] == candidate]:
        data = np.load(dest/f"id_{entry['name']}.npz")
        for j, family in enumerate(w["family"]):
            begin, end = int((w["event"][j]+.2)/dt), int((w["event"][j]+1.2)/dt)
            a = data["activity"][begin:end, j]
            direction = np.sign(data["error"][begin:end, j])
            recruitment.append(dict(seed=entry["seed"], family=family, scenario_id=w["ids"][j],
                short_bias=float(np.mean((a[:, :3, 0].mean(1)-a[:, 3:, 0].mean(1))*direction)),
                extend_bias=float(np.mean((a[:, 3:, 1].mean(1)-a[:, :3, 1].mean(1))*direction))))
    pd.DataFrame(recruitment).to_csv(dest/"activity_descriptive.csv", index=False)
    initial = history[(history.step == 0) & history.controller.str.startswith(candidate+"_")].dev_objective.mean()
    selected = np.mean([m["dev_objective"] for m in models if m["kind"] == candidate])
    lines = ["# v2 神经运动原语：实际初步实验", "", "2026-11-01。合成、受高度约束的平面接触模型；非真实果蝇数据、非实机验证。",
        "", f"实际训练 {len(models)} 个实例、合计 {sum(m['updates'] for m in models)} 次参数更新。每更新12回合；独立训练世界24、开发16。",
        f"测试回合 {len(frame)}，独立基础世界 {frame.scenario_id.nunique()}；按ID/OOD各32世界。优化种子不能增加世界样本量。",
        f"完整候选平均开发目标：未训练 {initial:.6f} → 开发选中 {selected:.6f}。这只证明本配方可训练。", "",
        "## 冻结后结果", "", table(summary, ["split", "kind", "heading_MAE", "speed_MAE", "servo_work_J", "failure"]), "",
        "## 图与原始记录", "", "![训练和联合任务](learning_and_test.png)", "", "![首个世界的机制轨迹](first_world_mechanism.png)", "",
        "[平面仿真动画](first_world_planar.gif)。固定展示首个ID世界/首个种子，未按成绩挑选。",
        "", "逐世界结果 metrics.csv、任务分层 by_family.csv、种子分层 by_seed.csv、描述性配对区间 paired.csv；全部轨迹保留。",
        "", "## 结论边界", "", "相位解码对所有方法共用；本批不证明它优于其他解码。两个种子和较短训练预算不能证明普遍或渐近优势。",
        "局部反馈、招募记忆和两原语贡献必须按重新训练消融解释；直接删除退化不等于不可替代。神经全零仅验证控制职责。",
        "简化模型没有高度/平衡和真实载荷转移；机械工作代理不等于电池能耗。模型参数没有在线学习。", ""]
    (dest/"result.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    analyze(parser.parse_args().output)
