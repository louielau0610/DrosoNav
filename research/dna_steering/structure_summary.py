"""Read-only summary and three preselected real-data prediction examples."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .fetch_ephys import VERSION

# Selected before model outcomes: first inspected a2 single, first a1 single,
# and first simultaneous a1/a2 recording. No best-performing example selection.
EXAMPLES = ["a2_s_03", "a1_s_02", "a1_a2_d_01"]


def prediction_examples(out):
    fig,axes = plt.subplots(3,1,figsize=(12,8))
    for ax,record in zip(axes,EXAMPLES):
        with np.load(out/"physiology"/"predictions"/(record+".npz")) as row:
            ax.plot(row["t"],row["observed"],color="black",lw=1.,label="Observed yaw (baseline centered)")
            for model,color in [("static","grey"),("shape_constrained","steelblue"),("generic_two_pole","darkorange")]:
                ax.plot(row["t"],row[model],color=color,lw=.8,alpha=.8,label=model)
            ax.fill_between(row["t"],0,1,where=~row["valid"],transform=ax.get_xaxis_transform(),
                            color="grey",alpha=.12,label="Excluded / calibration" if record==EXAMPLES[0] else None)
        ax.set(title=record,ylabel="Yaw (deg/s)",xlim=(0,120))
    axes[0].legend(fontsize=8,ncol=2)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Preselected animals: actual holdout predictions, including prediction failures")
    fig.tight_layout()
    fig.savefig(out/"prediction_examples.png",dpi=170)
    plt.close(fig)


def kernel_availability(out):
    """Expose undefined source outputs; finiteness alone does not prove reliability."""
    kernels = np.load(out/"physiology"/"author_kernels.npz")
    lags = kernels["physical_lags_s"]
    issues, available = [], {"a1":[],"a2":[]}
    for name in kernels.files:
        if name=="physical_lags_s":
            continue
        label,record = name[-4:],name[:-5]
        if np.isfinite(kernels[name]).all():
            available[label[:2]].append(kernels[name])
        else:
            with np.load(out/"physiology"/"processed"/(record+".npz")) as row:
                x = row[label][row["no_stim"]]
                n = round(.20*len(x))
                issues.append(dict(record=record,label=label,neural_sd_Hz=float(np.std(x[:n])),
                                   samples=n,nonfinite_values=int(np.sum(~np.isfinite(kernels[name]))),
                                   reason="No neural variation in the prescribed first20% no-stim segment; source spectral division undefined"))
    (out/"kernel_failures.json").write_text(json.dumps(issues,indent=2),encoding="utf-8")
    fig,axes = plt.subplots(1,2,figsize=(10,3.8))
    order = np.argsort(lags)
    shown = np.abs(lags[order])<=.5
    for ax,kind in zip(axes,["a1","a2"]):
        curves = np.asarray(available[kind])[:,order][:,shown]
        ax.plot(lags[order][shown],curves.T,color="steelblue",lw=.8,alpha=.25)
        ax.plot(lags[order][shown],curves.mean(axis=0),color="black",lw=1.5,label="Mean of finite outputs only; reliability unverified")
        missing = sum(r["label"].startswith(kind) for r in issues)
        ax.set(title=f"{kind}: {len(curves)} finite outputs, {missing} undefined",xlabel="Behavior delay from neural input (s)",ylabel="Author filter units")
        ax.axhline(0,color="grey",lw=.5);ax.axvline(0,color="grey",lw=.5,ls="--")
        ax.legend(fontsize=7)
    fig.suptitle("Partial reproduction: undefined kernels retained; all20 animals stay in prediction comparison",fontsize=9)
    fig.tight_layout()
    fig.savefig(out/"kernel_availability.png",dpi=170)
    plt.close(fig)
    return issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    out = args.out
    # Reporting requires the completed fixed analysis; no model calls occur here.
    complete = json.loads((out/"physiology"/"complete.json").read_text(encoding="utf-8"))
    reduction = json.loads((out/"reduction"/"result.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(out/"physiology"/"summary.csv")
    metrics = pd.read_csv(out/"physiology"/"animal_holdout_metrics.csv")
    paired = pd.read_csv(out/"physiology"/"paired_animal_statistics.csv")
    qc = pd.read_csv(out/"physiology"/"spike_qc.csv").fillna({"flags":""})
    failed_baseline = metrics.assign(failed=metrics.NMSE>=1).groupby("model").failed.sum()
    summary["not_better_than_baseline_animals"] = summary.model.map(failed_baseline)
    summary.to_csv(out/"summary.csv",index=False)
    prediction_examples(out)
    kernel_issues = kernel_availability(out)
    root = Path(__file__).parent
    frozen_source = root/"results"/"phase03_20261031_01"/"frozen_source"
    core = ["envs.py","controllers.py","evaluate.py","torch_models.py","phase3_models.py"]
    old_core = {name:(root/name).read_bytes()==(frozen_source/name).read_bytes() for name in core}
    core_note = ("Phase3核心五文件与冻结副本逐字节相同；没有修改其控制器或测试。" if all(old_core.values())
                 else "部分Phase3核心文件与冻结副本不同，具体差异标记见verification.json；本脚本不修改这些文件。")
    verification = dict(version=VERSION,animals=complete["animals"],animal_model_evaluations=len(metrics),
                        paired_reduction_comparisons=4*reduction["paired_worlds_per_variant"],
                        reduction_closed_loop_episodes=8*reduction["paired_worlds_per_variant"],
                        new_final_controller_test_episodes=0,new_controller_tuning_evaluations=0,
                        old_phase3_core_matches_frozen_source=old_core,
                        preselected_prediction_examples=EXAMPLES,
                        attempted_left_cell_kernels=23,undefined_source_kernels=len(kernel_issues),
                        flagged_channels=int((qc["flags"]!="").sum()),total_observed_channels=len(qc))
    (out/"verification.json").write_text(json.dumps(verification,indent=2),encoding="utf-8")
    shutil.copy2(Path(__file__),out/"structure_summary.py")
    lines = ["# 结构归约与真实数据初步验证：实际结果", "",
             f"版本 {VERSION}。控制器整定次数0；新增最终控制测试0。旧开发48世界×4结构×2实现，共384次闭环逐值验证。",
             f"最大航向差 {reduction['max_heading_difference']:.3g} rad；竞争置零后可由普通二阶滤波器复现。",
             "去慢删除直流反馈，交换可化为正权重双低通。现有消融未识别真实神经元的独特必要性。", "",
             "公开 Dataverse v1.2，20只动物固定开头至多120s，前20s作基线校准；29个实际通道、尝试估计23条左侧细胞核。",
             "整只动物外层留出，内层选择参数。形状约束与通用双极点模型各150候选/折，分别2/4个读出增益，另有截距。", "",
             "| 模型 | 平均NMSE | 中位NMSE | 平均R² | 未超过校准均值基线的动物 |",
             "|---|---:|---:|---:|---:|"]
    for row in summary.to_dict(orient="records"):
        lines.append(f"| {row['model']} | {row['mean_NMSE']:.4f} | {row['median_NMSE']:.4f} | {row['mean_R2']:.4f} | {row['not_better_than_baseline_animals']}/20 |")
    pair = paired.iloc[0]
    lines += ["", f"形状约束减通用模型的NMSE：{pair.delta_NMSE:+.4f}，动物配对描述性95%区间 [{pair.ci95_low:+.4f}, {pair.ci95_high:+.4f}]。负值表示形状约束误差较低。",
              "NMSE低于1才优于该动物前20s校准均值预测器。区间针对已存留出预测，不包含重拟合变异。",
              f"固定检测规则产生 {verification['flagged_channels']}/{len(qc)} 个低/高检出率或短间隔标记通道；均保留，没有按结果排除。",
              f"原作者谱核在 {len(kernel_issues)}/23 条记录上不可识别：a2_s_04、a2_s_06 的指定估计片段没有放电率变化，产生除零。原始非有限结果保留，未换窗口、加正则化或替换估计；20只动物的预测比较没有删样本。",
              "另外21条仅为有限数值输出，图中仍有巨大变异和近常数偏移，不能据此认定响应核可靠或原论文的生理结果已复现。",
              "仅3只动物同时记录两类型；固定脉冲阈值没有人工真值、部分输入缺失、对称平滑不是实时估计。此结果不是生理因果证明或完整论文复现。", "",
              "工程误差→动作模型与生理放电→行为模型具有不同输入输出，不能直接互相替代参数。",
              core_note, "",
              "[结构推导](reduction/result.md) · [动物比较细节](physiology/result.md) · [全部动物指标](physiology/animal_holdout_metrics.csv) · [逐折权重](physiology/fold_models.json)",
              "", "![预先指定动物的预测](prediction_examples.png)",
              "", "![谱核有限值输出与失败数量](kernel_availability.png)"]
    (out/"result.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
