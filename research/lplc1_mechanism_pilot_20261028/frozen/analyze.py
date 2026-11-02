"""Predeclared cluster bootstrap, three figure groups, and factual reporting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from configuration import ROOT, MODES, write_json
from controllers import GAINS, propose
from environment import pack_scene, nominal_labels

MODEL_ORDER = ["B0", "B1", "B2", "M", "A0", "A1"]
MEASURES = ["collision", "false_slow", "restricted_time", "timeout", "success"]
COLORS = dict(zip(MODEL_ORDER, ["#334155","#ca8a04","#7c3aed","#059669","#dc2626","#0284c7"]))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def paired_analysis(frame, repetitions=2000):
    ids = np.sort(frame.base_id.unique())
    if len(ids) != 420 or len(frame) != 10080:
        raise ValueError("Main test analysis requires all 420 complete geometry blocks.")
    rng = np.random.default_rng(4401)
    draws = rng.integers(0, len(ids), (repetitions, len(ids)))
    summaries, comparisons, draws_by_key = [], [], {}
    for condition in ("C", "D"):
        cf = frame[frame.condition == condition]
        for model in MODEL_ORDER:
            f = cf[cf.configuration == model]
            grouped = f.groupby("base_id")[MEASURES+["nominal_safe"]].mean().reindex(ids)
            for metric in MEASURES:
                denominator = grouped.nominal_safe.to_numpy() if metric == "false_slow" else np.ones(len(ids))
                numerator = grouped[metric].to_numpy()
                value = numerator.sum()/denominator.sum()
                bootstrap = numerator[draws].sum(1)/denominator[draws].sum(1)
                lo, hi = np.quantile(bootstrap, [.025, .975])
                summaries.append({"condition":condition, "configuration":model, "metric":metric,
                                  "value":value,"lower":lo,"upper":hi,
                                  "episodes":len(f),
                                  "nominal_safe_episodes":int(f.nominal_safe.sum())})
                draws_by_key[condition, model, metric] = (value, bootstrap)
        for other in ("B0", "B1", "B2", "A0", "A1"):
            for metric in MEASURES:
                a, da = draws_by_key[condition, "M", metric]
                b, db = draws_by_key[condition, other, metric]
                difference = da-db
                lo, hi = np.quantile(difference, [.025, .975])
                comparisons.append({"condition":condition, "comparison":f"M-{other}", "metric":metric,
                                    "difference":a-b,"lower":lo,"upper":hi,
                                    "sign_convention":"M minus comparator; negative is better except success"})
    return pd.DataFrame(summaries), pd.DataFrame(comparisons), draws_by_key


def calibration_diagnostics(work):
    revision = work["revision"]
    folder = ROOT/"calibration"/revision
    data = np.load(folder/"replay_full.npz")
    scenes = read_json(ROOT/"scenes_calibration.json")
    noise_stats = {condition:{"visible":0,"active":0,"noise_only":0,"saturated":0}
                   for condition in ("C","D")}
    for j, (start, end) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:])):
        scene = pack_scene(scenes[int(data["base_id"][j])], int(data["mirror"][j]),
                           str(data["condition"][j]))
        if not nominal_labels(scene)[0]:
            continue
        info = data["details"][start:end]
        t = info[:, 6]
        dx, dy = scene[0]+scene[2]*t-(1+t), scene[1]+scene[3]*t
        distance = np.hypot(dx, dy)
        radial = (dx*(scene[2]-1)+dy*scene[3])/distance
        theta = 2*np.arcsin(np.minimum(1., scene[4]/distance))
        derivative = -2*scene[4]*radial/(distance*np.sqrt(np.maximum(1e-12,distance**2-scene[4]**2)))
        true_e = np.maximum(0,derivative)/np.maximum(theta,.02)
        visible, measured_active = info[:,7]>0, info[:,5]>0
        s = noise_stats[str(data["condition"][j])]
        s["visible"] += int(visible.sum())
        s["active"] += int((visible & measured_active).sum())
        s["noise_only"] += int((visible & measured_active & (true_e <= .5)).sum())
        s["saturated"] += int((visible & (info[:,5]>=1)).sum())
    for stats in noise_stats.values():
        for key in ("active","noise_only","saturated"):
            stats[key+"_fraction"] = stats[key]/stats["visible"] if stats["visible"] else None
    frame = pd.read_csv(folder/"episodes.csv")
    selected = []
    for model, spec in work["selected"].items():
        keep = ((frame.configuration == model) &
                np.isclose(frame.threshold, spec["threshold"]) &
                np.isclose(frame.width, spec.get("width",0)))
        for condition in ("C","D"):
            f = frame[keep & (frame.condition == condition)]
            selected.append({
                "model":model,"condition":condition,
                "no_feasible_fraction":float(f.no_feasible_steps.sum()/f.steps.sum()),
                "no_feasible_resolved_by_removing_uncertainty_fraction":
                    float(f.no_feasible_without_inflation.sum()/f.steps.sum()),
                "false_slow":float(f.loc[f.nominal_safe>0,"false_slow"].mean()),
            })
    result = {"noise_on_shared_nominal_safe_replay":noise_stats,
              "selected_closed_loop":selected,
              "interpretation":"Noise-only means measured L>0 but analytical noiseless e<=0.5, not every harmless expansion.",
              "test_data_used":False}
    write_json(folder/"diagnostics.json",result)
    return result


def plot_tradeoff(work, test_summary):
    curves = read_json(ROOT/"calibration"/work["revision"]/"tradeoff.json")
    fig, ax = plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for model in MODEL_ORDER:
        items = [x for x in curves if x["model"]==model]
        xs = [x["all_scenarios"]["false_slow"]*100 for x in items]
        ys = [x["all_scenarios"]["collision"]*100 for x in items]
        ax[0].scatter(xs,ys,color=COLORS[model],s=18,label=model,alpha=.7)
        if len(items)>1:
            order=np.argsort(xs);ax[0].plot(np.array(xs)[order],np.array(ys)[order],
                                           color=COLORS[model],lw=.7,alpha=.5)
    ax[0].axvline(5,color="black",ls="--",lw=.8)
    ax[0].set(title="Calibration: pooled C/D (not exact rate matching)",
              xlabel="Nominal-safe false slowing (%)",ylabel="All-scenario collision (%)")
    ax[0].legend(ncol=3)
    if test_summary is not None:
        s=test_summary[test_summary.condition=="D"]
        for model in MODEL_ORDER:
            x=s[(s.configuration==model)&(s.metric=="false_slow")].iloc[0]
            y=s[(s.configuration==model)&(s.metric=="collision")].iloc[0]
            ax[1].errorbar(x.value*100,y.value*100,
                xerr=np.array([[x.value-x.lower],[x.upper-x.value]])*100,
                yerr=np.array([[y.value-y.lower],[y.upper-y.value]])*100,
                fmt="o",color=COLORS[model],capsize=2)
            ax[1].annotate(model,(x.value*100,y.value*100),xytext=(4,5),textcoords="offset points")
        ax[1].set(title="Held-out D: one frozen point per configuration",
                  xlabel="Nominal-safe false slowing (%)",ylabel="Collision (%)")
    else:
        ax[1].text(.5,.5,"Held-out test not run",ha="center",va="center")
        ax[1].set_axis_off()
    fig.savefig(ROOT/"figures"/"01_tradeoff.png",dpi=170);plt.close(fig)


def plot_mechanism(work):
    data=np.load(ROOT/"calibration"/work["revision"]/"replay_full.npz")
    features,details=data["features"],data["details"]
    fig,ax=plt.subplots(1,3,figsize=(13.5,4),layout="constrained")
    beta=(np.arange(12)+.5)*7.5
    coefficients={"M":GAINS,"A0":np.full(12,GAINS.mean()),"A1":GAINS[::-1]}
    profile_rows=[]
    for model in ("M","A0","A1"):
        spec=work["selected"][model]
        raw_sum=np.zeros(12);count=np.zeros(12);false_count=np.zeros(12);negative=np.zeros(12)
        first_alarm=[]
        for start,end in zip(data["offsets"][:-1],data["offsets"][1:]):
            z=0.;first=-1.
            for j in range(start,end):
                q, label, bearing, theta, e, looming, t, visible, _=details[j]
                pref,z_next,raw=propose(MODES[model],features[j],q,bearing,looming,z,
                                       spec["threshold"],spec.get("width",0.),np.zeros(8))
                if q:
                    k=min(11,int(abs(bearing)/(np.pi/24)))
                    raw_sum[k]+=raw;count[k]+=1
                    directional=np.clip((z-spec["threshold"])/(1-spec["threshold"]),0,1)
                    if label==0:
                        negative[k]+=1;false_count[k]+=float(directional>.3)
                    if first<0 and pref<.7:
                        first=t
                z=z_next
            first_alarm.append(first)
        means=np.divide(raw_sum,count,out=np.zeros(12),where=count>0)
        errors=np.divide(false_count,negative,out=np.zeros(12),where=negative>0)
        ax[0].plot(beta,coefficients[model],label=model,color=COLORS[model])
        ax[1].plot(beta,means,label=model,color=COLORS[model])
        ax[2].plot(beta,errors*100,label=model,color=COLORS[model])
        for k in range(12):
            profile_rows.append({"model":model,"absolute_bearing_degrees":beta[k],
                                 "frames":int(count[k]),"mean_raw_response":means[k],
                                 "negative_frames":int(negative[k]),
                                 "directional_false_activation_fraction":errors[k]})
    ax[0].set(title="Fixed spatial coefficients",ylabel="Gain")
    ax[1].set(title="Same calibration replay",ylabel="Mean directional response")
    ax[2].set(title="Non-danger replay frames (not navigation FPR)",
              ylabel="Directional activation > 0.3 (%)")
    for a in ax:
        a.set_xlabel("Absolute bearing (degrees)");a.legend()
    fig.savefig(ROOT/"figures"/"02_mechanism.png",dpi=170);plt.close(fig)
    pd.DataFrame(profile_rows).to_csv(ROOT/"mechanism_profiles.csv",index=False)


def plot_results(summary,comparisons):
    fig,ax=plt.subplots(1,3,figsize=(13,4.3),layout="constrained")
    for panel,metric in enumerate(("collision","false_slow","restricted_time")):
        for ci,condition in enumerate(("C","D")):
            s=summary[(summary.condition==condition)&(summary.metric==metric)].set_index("configuration")
            x=np.arange(6)+(ci-.5)*.32
            v=s.loc[MODEL_ORDER,"value"].to_numpy()
            scale=1 if metric=="restricted_time" else 100
            lo=s.loc[MODEL_ORDER,"lower"].to_numpy();hi=s.loc[MODEL_ORDER,"upper"].to_numpy()
            ax[panel].bar(x,v*scale,width=.3,label=condition,alpha=.85 if ci else .5)
            ax[panel].errorbar(x,v*scale,yerr=np.vstack((v-lo,hi-v))*scale,
                              fmt="none",ecolor="black",capsize=2,lw=.7)
        ax[panel].set_xticks(np.arange(6),MODEL_ORDER)
        ax[panel].set_title({"collision":"Collision (%)","false_slow":"Nominal-safe false slowing (%)",
                             "restricted_time":"Restricted completion time (s)"}[metric])
        ax[panel].legend()
    fig.suptitle("420 geometry clusters; paired 95% bootstrap intervals")
    fig.savefig(ROOT/"figures"/"03_results.png",dpi=170);plt.close(fig)


def gates_and_report(work,summary,comparisons,frame,timing,diagnostics):
    def value(condition,model,metric):
        return float(summary[(summary.condition==condition)&(summary.configuration==model)&
                             (summary.metric==metric)].iloc[0].value)
    def difference(condition,other,metric):
        return comparisons[(comparisons.condition==condition)&
                           (comparisons.comparison==f"M-{other}")&
                           (comparisons.metric==metric)].iloc[0]
    simple=work["strongest_simple"]
    tests=[]
    for other in ("B0",simple):
        d=difference("D",other,"collision")
        tests.append((f"D 碰撞相对 {other} 改善至少 3pp 且区间支持改善",
                      bool(d.difference<=-.03 and d.upper<0),
                      f"M−{other}={d.difference*100:+.2f}pp，95% [{d.lower*100:+.2f},{d.upper*100:+.2f}]pp"))
    for other in ("A0","A1"):
        d=difference("D",other,"collision")
        fs=difference("D",other,"false_slow")
        tests.append((f"M 对 {other} 的独立优势",
                      bool(d.upper<0 and fs.difference<=.02),
                      f"碰撞差 {d.difference*100:+.2f}pp [{d.lower*100:+.2f},{d.upper*100:+.2f}]；误减速差 {fs.difference*100:+.2f}pp"))
    fs=difference("D",simple,"false_slow")
    ratio=value("D","M","restricted_time")/value("D",simple,"restricted_time")
    tests.append(("误减速增加≤2pp",bool(fs.difference<=.02),f"{fs.difference*100:+.2f}pp"))
    tests.append(("受限完成时间增加≤5%",bool(ratio<=1.05),f"{(ratio-1)*100:+.2f}%"))
    tests.append(("超时率不增加",bool(value("D","M","timeout")<=value("D",simple,"timeout")),
                  f"M={value('D','M','timeout')*100:.2f}%，{simple}={value('D',simple,'timeout')*100:.2f}%"))
    normal=max(difference("C",b,"collision").difference for b in ("B0",simple))
    tests.append(("C 碰撞实用恶化≤1pp",bool(normal<=.01),f"相对 B0/{simple} 最大差 {normal*100:+.2f}pp"))
    module95=timing["M"]["module_p95_ms"];total95=timing["M"]["total_p95_ms"]
    tests.append(("模块 p95≤5ms 且总控制 p95≤50ms",
                  bool(module95<=5 and total95<=50),f"{module95:.4f} / {total95:.4f}ms"))
    budget_ok=all(work["selected"][m]["summary"]["false_slow"]<=.05 for m in MODEL_ORDER)
    tests.append(("校准的共同 5% 误减速预算可实现",budget_ok,
                  "全部满足" if budget_ok else "至少一个配置超出；不能称严格匹配"))
    all_pass=all(row[1] for row in tests)
    identical=[]
    mf=frame[frame.configuration=="M"].set_index(["base_id","mirror","condition"]).sort_index()
    for other in ("B1","B2","A0","A1"):
        of=frame[frame.configuration==other].set_index(["base_id","mirror","condition"]).sort_index()
        identical.append({"comparator":other,
                          "identical_all_primary_episode_outcomes":
                          bool(np.array_equal(mf[MEASURES].values,of[MEASURES].values))})
    write_json(ROOT/"decision.json",{
        "mechanism_gate_passed":all_pass,
        "next_stage":"eligible_for_small_constrained_network_study" if all_pass else "do_not_upgrade_to_network_training",
        "calibration_budget_met_by_all":budget_ok,
        "criteria":[{"criterion":a,"passed":b,"evidence":c} for a,b,c in tests],
        "exact_outcome_comparisons":identical,
        "note":"Absence of a significant effect is not a proof of mathematical equivalence.",
    })
    lines=["# LPLC1 机制前置验证：实际运行报告","",
           "日期：2026-10-28。数据为协议授权的二维合成仿真；本轮只拟合 B2 的 8 系数逻辑回归，未训练神经网络。","",
           ("**判定：通过本轮机制门槛，可考虑下一阶段小型约束网络对照。**" if all_pass else
            "**判定：没有通过本轮独立机制收益门槛，不进入可训练神经网络阶段。**"),"",
           "## 执行与协议","",
           f"使用用户确认的现有 experiment_plan.md；全文保存为 [protocol.md](protocol.md)。最终共同实现为 {work['revision']}，变更理由见 [implementation_notes.md](implementation_notes.md)。",
           "开发 60、校准 120、留出测试 420 个独立基础几何；每个展开左右镜像和 C/D。留出测试六配置共 10080 个 episode，完整完成；测试没有阈值扫描、重采样或事后选参。","",
           "| 阶段 | 闭环episode | 名义回放 | 独立基础几何 |","|---|---:|---:|---:|",
           "| r0 开发四组共同权重 | 960 | 240 | 60 |",
           "| r1 修正后开发四组共同权重 | 960 | 240 | 同一60 |",
           "| 校准规定的全部工作点 | 58080 | 480 | 120 |",
           "| 唯一冻结留出测试 | 10080 | 0 | 420 |","",
           "阈值、权重和镜像重复不当作独立几何；名义回放用于校准标签/诊断，不作为额外闭环成功数据。首次 JIT 编译在 episode 前失败，修复后运行；执行故障不计科学阴性。","",
           "## 冻结工作点与预算","",
           "校准按 C/D 合并的名义安全误减速上限选点；危险场景碰撞率用于择优。共同阈值集合并不保证实际误减速率相等。","",
           "| 配置 | 阈值 | B1 宽度 | 校准安全误减速 | 是否≤5% |",
           "|---|---:|---:|---:|---|"]
    for m in MODEL_ORDER:
        spec=work["selected"][m];f=spec["summary"]["false_slow"]
        lines.append(f"| {m} | {spec['threshold']:.2f} | {np.rad2deg(spec.get('width',0)):.0f}° | {f*100:.2f}% | {'是' if f<=.05 else '否'} |")
    lines.extend(["",f"校准选定最强简单替代：**{simple}**。选择结果保存在 [working_points.json](working_points.json)，测试前已冻结。","",
                  "B2 的实际拟合记录在 calibration/"+work["revision"]+"/b2_fit.json：只使用有合法角运动特征的可见回放帧，未出现合法特征的几何仍保留在全部闭环校准和评价中，不因为训练帧为空而删场景。","",
                  "## 留出测试主结果","",
                  "误减速的分母仅为名义安全场景；时间对碰撞/超时统一记为 25 s。","",
                  "| 条件 | 配置 | 碰撞 | 安全场景误减速 | 受限时间(s) | 超时 | 到达 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for c in ("C","D"):
        for m in MODEL_ORDER:
            lines.append(f"| {c} | {m} | {value(c,m,'collision')*100:.2f}% | {value(c,m,'false_slow')*100:.2f}% | {value(c,m,'restricted_time'):.3f} | {value(c,m,'timeout')*100:.2f}% | {value(c,m,'success')*100:.2f}% |")
    lines.extend(["","## M 与全部对照的配对比较","",
                  "差值为 M−对照，碰撞/误减速/时间的负值较好。以 420 个基础几何整体配对重采样 2000 次，镜像与时间步不作为独立样本。","",
                  "| 条件 | 对照 | 碰撞差及95%区间(pp) | 误减速差及95%区间(pp) | 时间差及95%区间(s) |",
                  "|---|---|---|---|---|"])
    for c in ("C","D"):
        for other in ("B0","B1","B2","A0","A1"):
            cells=[]
            for metric in ("collision","false_slow","restricted_time"):
                d=difference(c,other,metric);scale=1 if metric=="restricted_time" else 100
                cells.append(f"{d.difference*scale:+.3f} [{d.lower*scale:+.3f}, {d.upper*scale:+.3f}]")
            lines.append(f"| {c} | {other} | "+" | ".join(cells)+" |")
    lines.extend(["","## 预先规定的分层解释","",
                  "以下仅解释效应分布，不替换 D 条件总体终点，也不用于重新选参。","",
                  "| D 相遇类型 | 独立基础几何 | B0碰撞 | 最强简单替代碰撞 | M碰撞 | A0碰撞 | A1碰撞 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for kind in ("crossing","head_on","parallel"):
        f=frame[(frame.condition=="D")&(frame.kind==kind)]
        values=[f.loc[f.configuration==m,"collision"].mean()*100 for m in ("B0",simple,"M","A0","A1")]
        lines.append(f"| {kind} | {f.base_id.nunique()} | "+" | ".join(f"{x:.2f}%" for x in values)+" |")
    weak=frame[(frame.condition=="D")&(frame.weak_expansion>0)]
    lines.extend(["",f"弱扩张分层有 {weak.base_id.nunique()} 个独立基础几何。它由名义回放前 0.30 s 的真值扩张定义，不按控制器表现筛选。",
                  "若优势只集中于一种类型或该分层，不据此宣称整体机制成立；若各分层区间/样本不足，保留不确定性。"])
    lines.extend(["","## 继续/停止门槛逐条核对","",
                  "| 门槛 | 结果 | 实测依据 |","|---|---|---|"])
    for name,passed,evidence in tests:
        lines.append(f"| {name} | {'通过' if passed else '未通过'} | {evidence} |")
    lines.extend(["","## 共同处理诊断与解释边界","",
                  "r0 的目标终端代价污染误减速计数；r1 对六配置统一修正并重做开发权重选择。r0 全部开发结果及源码保留，未访问测试集后再修正。",
                  "r1 保留原始角宽噪声、低通、距离历史和不确定性膨胀。下表仅使用校准回放与已选校准工作点，不利用测试表现诊断调参。","",
                  "| 条件 | 安全回放扩张触发/可见步 | 其中测量触发但无噪声几何未过阈值/可见步 |",
                  "|---|---:|---:|"])
    for c in ("C","D"):
        s=diagnostics["noise_on_shared_nominal_safe_replay"][c]
        lines.append(f"| {c} | {s['active_fraction']*100:.2f}% | {s['noise_only_fraction']*100:.2f}% |")
    lines.extend(["","完整无可行候选计数见 [校准诊断](calibration/"+work["revision"]+"/diagnostics.json)。去除膨胀仅作诊断，没有执行诊断动作或削弱 B0。",
                  "若共同保守性使 5% 预算不可实现，本轮不足以在该预算下检验 H1；不能把这个限制包装成空间机制无效。即使某项碰撞率下降，也必须结合误减速、时间和 A0/A1 判断。",
                  "区间跨零表示当前有限样本不能确认差异，不是严格等价性证明。B1/B2 点估计相近只说明简单替代有竞争力；未额外设计事后等价检验。","",
                  "## 运行成本","",
                  "所有配置固定每二十步计时，保存原始样本；排除 JIT 编译。以下是此次多进程 CPU 运行的实测分布，不是硬件实时性保证。","",
                  "| 配置 | 新增模块p95(ms) | 公共规划p95(ms) | 总控制p95(ms) |",
                  "|---|---:|---:|---:|"])
    for m in MODEL_ORDER:
        t=timing[m];lines.append(f"| {m} | {t['module_p95_ms']:.5f} | {t['planner_p95_ms']:.5f} | {t['total_p95_ms']:.5f} |")
    lines.extend(["","## 图与可复现材料","",
                  "![校准权衡与留出工作点](figures/01_tradeoff.png)","",
                  "![空间剖面与共同校准回放](figures/02_mechanism.png)","",
                  "第二图的错误是共同校准回放中相对于 2 s 风险标签的方向分支误触发，不是闭环碰撞率。","",
                  "![六配置主结果](figures/03_results.png)","",
                  "- [逐 episode 测试记录](test/episodes.csv)、[场景参数](scenes_test.json)、[配对区间](paired_comparisons.csv)。",
                  "- [结果汇总及区间](test_summary.csv)、[运行成本](timing_summary.json)、[门槛判定](decision.json)。",
                  "- 开发/校准原始结果、B2 拟合、唯一工作点和 [测试前冻结记录](pretest_freeze.json) 均保留。",
                  "- 运行命令见 [README.md](README.md)，结构和行号见 [implementation.md](implementation.md)。","",
                  "## 下一阶段决定","",
                  ("本轮仅支持把该空间约束转为小型网络结构先验的下一步比较，不能宣称神经网络创新已成立。" if all_pass else
                   "本轮不支持向约束神经网络训练升级。保留全部结果；不通过增加任务、调噪声、追加留出样本或重新训练 MaleCNS 寻找胜出。"),
                  "只有既定机制门槛通过，下一阶段才比较相同容量、输入、数据和计算预算的约束小网络与普通网络。本轮没有实施该阶段。",""])
    (ROOT/"report.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    work=read_json(ROOT/"working_points.json")
    (ROOT/"figures").mkdir(exist_ok=True)
    diagnostics_path=ROOT/"calibration"/work["revision"]/"diagnostics.json"
    diagnostics=(read_json(diagnostics_path) if diagnostics_path.exists()
                 else calibration_diagnostics(work))
    test_path=ROOT/"test"/"episodes.csv"
    if not test_path.exists():
        plot_tradeoff(work,None);plot_mechanism(work)
        write_json(ROOT/"analysis_status.json",{"calibration_diagnostics_complete":True,
                                               "test_analyzed":False})
        print("Calibration diagnostics and two figure groups saved; no held-out analysis.")
        return
    frame=pd.read_csv(test_path)
    summary,comparisons,_=paired_analysis(frame)
    summary.to_csv(ROOT/"test_summary.csv",index=False)
    comparisons.to_csv(ROOT/"paired_comparisons.csv",index=False)
    sliced=[]
    for (condition,kind,model), group in frame.groupby(["condition","kind","configuration"]):
        safe=group[group.nominal_safe>0]
        sliced.append({"condition":condition,"kind":kind,"configuration":model,
                       "base_geometries":group.base_id.nunique(),"episodes":len(group),
                       "collision":float(group.collision.mean()),
                       "false_slow":float(safe.false_slow.mean()),
                       "restricted_time":float(group.restricted_time.mean())})
    pd.DataFrame(sliced).to_csv(ROOT/"stratified_summary.csv",index=False)
    timing_data=np.load(ROOT/"test"/"episodes.timing.npz")
    timing={}
    for model in MODEL_ORDER:
        sample=timing_data["samples"][timing_data["model"]==MODES[model]]*1000
        timing[model]={f"{name}_{stat}_ms":float(np.quantile(sample[:,i],q))
                       for i,name in enumerate(("preprocess","module","planner","total"))
                       for stat,q in (("median",.5),("p95",.95))}
        timing[model]["sample_count"]=len(sample)
    write_json(ROOT/"timing_summary.json",timing)
    plot_tradeoff(work,summary);plot_mechanism(work);plot_results(summary,comparisons)
    gates_and_report(work,summary,comparisons,frame,timing,diagnostics)
    write_json(ROOT/"analysis_status.json",{"calibration_diagnostics_complete":True,
                                           "test_analyzed":True,
                                           "bootstrap_repetitions":2000,"geometry_clusters":420})
    print((ROOT/"report.md").as_posix())


if __name__=="__main__":
    main()
