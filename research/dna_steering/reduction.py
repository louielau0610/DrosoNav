"""Exact discrete-time reduction, without controller fitting or new test selection."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import freqz, lfilter

from .envs import Config, scenarios
from .evaluate import rollout_policy
from .phase3_models import BioIntervention
from .fetch_ephys import VERSION


def coefficients(parameters, dt, variant="no_competition"):
    """Return exact b/a in powers of z^-1, including the current-sample update."""
    extra, gs, damping, tf, gap, _ = parameters
    pf, ps = np.exp(-dt/np.array([tf, tf+gap]))
    weights = {"no_competition": (gs+extra, -extra), "no_fast": (0., gs),
               "no_slow": (gs+extra, -gs-extra), "swap": (gs, extra)}
    wf, ws = weights[variant]
    b = np.array([wf*(1-pf)+ws*(1-ps), -wf*(1-pf)*ps-ws*(1-ps)*pf])
    a = np.array([1., -pf-ps, pf*ps])
    return b, a, damping


class GenericFilter:
    """A conventional two-pole, one-zero recurrence on the same causal drive."""
    def __init__(self, parameters, count, config, variant="no_competition"):
        self.b, self.a, self.damping = coefficients(parameters, config.dt, variant)
        self.x_previous = np.zeros(count)
        self.y_previous = np.zeros(count)
        self.y_older = np.zeros(count)

    def act(self, observation):
        drive = np.arctan2(observation[:,0], observation[:,1])-self.damping*observation[:,2]
        raw = (self.b[0]*drive+self.b[1]*self.x_previous
               -self.a[1]*self.y_previous-self.a[2]*self.y_older)
        self.x_previous = drive.copy()
        self.y_older, self.y_previous = self.y_previous, raw.copy()
        return raw


def competitive_readout(fast, slow, competition):
    right = np.maximum(fast, 0)+np.maximum(slow, 0)
    left = np.maximum(-fast, 0)+np.maximum(-slow, 0)
    return np.maximum(right-competition*left, 0)-np.maximum(left-competition*right, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    selected = frozen["selected"]["full"]
    p = next(row["parameters"] for row in frozen["controllers"] if row["name"] == selected)
    c = Config()
    # These are old development worlds. No Phase 3 confirmation is read or rerun.
    w = scenarios(seed=4100, per_family=16, config=c)
    rows, systems, traces = [], {}, {}
    for variant in ["no_competition", "no_fast", "no_slow", "swap"]:
        comparison_parameters = np.asarray(p).copy()
        comparison_parameters[-1] = 0.
        reference = rollout_policy(BioIntervention(variant, comparison_parameters, 48, c), w, c)
        conventional = rollout_policy(GenericFilter(p, 48, c, variant), w, c)
        b, a, _ = coefficients(p, c.dt, variant)
        systems[variant] = dict(b=b.tolist(), a=a.tolist(), dc_gain=float(b.sum()/a.sum()))
        for j, world in enumerate(w["ids"]):
            rows.append(dict(variant=variant, world=world,
                             max_raw_difference=float(np.max(np.abs(reference["raw"][:,j]-conventional["raw"][:,j]))),
                             max_heading_difference=float(np.max(np.abs(reference["theta"][:,j]-conventional["theta"][:,j])))))
        traces[variant+"_reference_raw"] = reference["raw"]
        traces[variant+"_generic_raw"] = conventional["raw"]
    pd.DataFrame(rows).to_csv(args.out/"equivalence.csv", index=False)
    np.savez_compressed(args.out/"development_traces.npz", **traces)

    # Deliberately engineered open-loop probes; these are not measured fly responses.
    t = np.arange(0, 4, c.dt)
    step = np.ones_like(t)
    impulse = np.r_[1., np.zeros(len(t)-1)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    probes = {"t_s": t}
    for variant, system in systems.items():
        b, a = system["b"], system["a"]
        step_response = lfilter(b, a, step)
        impulse_response = lfilter(b, a, impulse)
        probes[variant+"_step"] = step_response
        probes[variant+"_impulse"] = impulse_response
        axes[0,0].plot(t, step_response, label=variant)
        axes[0,1].plot(t, impulse_response, label=variant)
        freq, response = freqz(b, a, worN=1024, fs=1/c.dt)
        axes[1,0].semilogx(freq[1:], 20*np.log10(np.maximum(np.abs(response[1:]), 1e-10)), label=variant)
    axes[0,0].set(title="Engineered unit-drive step", xlabel="Time (s)", ylabel="Raw action")
    axes[0,1].set(title="Engineered unit-sample impulse", xlabel="Time (s)", ylabel="Raw action")
    axes[1,0].set(title="Exact discrete filter magnitude", xlabel="Frequency (Hz)", ylabel="Magnitude (dB)", ylim=(-50, 40))
    fast, slow = np.meshgrid(np.linspace(-10, 10, 101), np.linspace(-10, 10, 101))
    summed = fast+slow
    raw = competitive_readout(fast, slow, p[-1])
    nz = np.abs(summed) > 1e-10
    ratio = raw[nz]/summed[nz]
    axes[1,1].scatter(summed[nz], ratio, s=1, alpha=.2)
    axes[1,1].axhline(1+p[-1], color="k", ls="--")
    axes[1,1].set(title="Static competition: engineered drive pairs", xlabel="Fast + slow", ylabel="Readout / (fast + slow)")
    axes[0,0].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.out/"reduction.png", dpi=170)
    plt.close(fig)
    np.savez_compressed(args.out/"engineered_probes.npz", **probes)

    result = dict(version=VERSION, selected_controller=selected, parameters=p,
                  source_frozen=str(args.frozen), data_scope="old development worlds and labeled engineered probes",
                  optimization_evaluations=0, final_test_episodes=0, paired_worlds_per_variant=48,
                  systems=systems, max_raw_difference=max(r["max_raw_difference"] for r in rows),
                  max_heading_difference=max(r["max_heading_difference"] for r in rows),
                  competition=p[-1], observed_gain_ratio_range=[float(ratio.min()),float(ratio.max())],
                  exact_competition_gain_bound=[1.,1+p[-1]])
    (args.out/"result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out/"result.md").write_text(
        "# 结构归约结果\n\n"
        "本批只读 Phase 3 冻结参数，使用旧开发世界验证；没有整定、重新择模或重开确认。\n\n"
        "令输入 d=e−damping×ω，pf=exp(−dt/tf)，ps=exp(−dt/ts)，"
        "Hf=(1−pf)/(1−pf z⁻¹)，Hs=(1−ps)/(1−ps z⁻¹)。实际离散时间更新包含当前输入。\n\n"
        "| 操作（竞争置零） | 从 d 到原始动作的精确传递函数 | 直流增益 |\n"
        "|---|---|---|\n"
        "| 完整双通路 | (gs+extra)Hf−extra Hs | gs |\n"
        "| 去快 | gs Hs | gs |\n"
        "| 去慢 | (gs+extra)(Hf−Hs) | 0 |\n"
        "| 交换 | gs Hf+extra Hs | gs+extra |\n\n"
        "因此去慢删除了对恒定误差的持续反馈；交换后的模型是正权重双低通。"
        "这些消融没有独立识别真实 DNa01/DNa02 生理计算。\n\n"
        f"通用二阶差分实现与原实现：192 个开发世界回合，最大原始动作差 {result['max_raw_difference']:.3g}，"
        f"最大航向差 {result['max_heading_difference']:.3g} rad。全部差值见 equivalence.csv。\n\n"
        "竞争是无额外状态的静态读出。对非负双侧总驱动 R,L，令 q=R−L；"
        "当 R≥L 且 L≥cR 时，u=(1+c)q；当 L<cR 时，u=R−cL；另一侧对称。"
        "因此 0≤c≤1 时 u 与 q 同号，且 |q|≤|u|≤(1+c)|q|。q=0 时 u=0。\n\n"
        f"冻结完整模型 c={p[-1]:.6f}，同一内部状态下原始读出增幅至多 {100*p[-1]:.3f}%。"
        "这不是闭环误差或稳定性的百分比界限。也不等于论文中跨上游输入的双侧 see-saw 机制。\n\n"
        "现有人工双低通限定正权重；leadlag 的零点时间常数上限 .10 s、极点下限 .15 s，"
        "只覆盖滞后形式；两者均未覆盖完整双通路的全部等价滤波器。"
        "PID 的阴性对照结果仍有效。本批没有增加一轮性能比较。\n\n"
        "工程结论：持续分量及瞬态补偿有用；神经元命名和此处静态竞争没有建立独特计算贡献。"
        "下一步需以真实记录检验神经放电→行为映射，不能把本工程误差→动作的滤波器直接当作生理核。\n",
        encoding="utf-8")
    source = args.out/"source"
    source.mkdir()
    for name in ["reduction.py", "fetch_ephys.py", "phase3_models.py", "envs.py", "evaluate.py", "controllers.py"]:
        shutil.copy2(Path(__file__).with_name(name), source/name)
    print(json.dumps({k:result[k] for k in ["version","max_raw_difference","max_heading_difference","exact_competition_gain_bound"]}))


if __name__ == "__main__":
    main()
