"""Read-only inference and plotting for the single frozen confirmation batch."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .run_phase2 import save_json,save_csv
from .phase3_models import VARIANTS


def aggregate(frame):
    rows=[]
    for name,d in frame.groupby("controller",sort=False):
        for family in ["all","step","tracking","disturbance"]:
            x=d if family=="all" else d[d.family==family]
            steps=x[x.family=="step"]; disturbances=x[x.family=="disturbance"]
            tracking=x[x.family=="tracking"]
            mean=lambda s:float(s.mean()) if s.notna().any() else None
            rows.append(dict(controller=name,family=family,n=len(x),nIAE_rad=mean(x.nIAE_rad),
                tracking_MAE_rad=mean(tracking.nIAE_rad),step_overshoot_rad=mean(steps.overshoot_rad),
                step_restricted_settle_s=mean(steps.restricted_settle_s),
                disturbance_restricted_recovery_s=mean(disturbances.restricted_settle_s),
                successful_step_settle_s=mean(steps.settle_or_recovery_s),
                successful_disturbance_recovery_s=mean(disturbances.settle_or_recovery_s),
                unsettled_step_fraction=mean(steps.settle_censored.astype(float)),
                unrecovered_disturbance_fraction=mean(disturbances.settle_censored.astype(float)),
                action_TV=mean(x.action_TV),failure_rate=mean(x.failure.astype(float)),
                failures=int(x.failure.sum()),oscillations=int(x.oscillation.sum()),divergences=int(x.divergence.sum())))
    return rows


def paired_interval(frame,reference,controller,metric,family="all",replicates=5000):
    left=frame[frame.controller==reference].set_index("scenario_id")
    right=frame[frame.controller==controller].set_index("scenario_id")
    if set(left.index)!=set(right.index):
        raise ValueError("Paired worlds differ")
    right=right.loc[left.index]
    keep=(left.family==family) if family!="all" else np.ones(len(left),dtype=bool)
    a=left.loc[keep,metric].astype(float); b=right.loc[keep,metric].astype(float)
    valid=a.notna() & b.notna()
    a,b=a[valid],b[valid]
    delta=(b-a).to_numpy()
    rng=np.random.default_rng(6731)
    labels=left.loc[a.index,"family"].to_numpy()
    samples=np.zeros(replicates)
    for group in np.unique(labels):
        values=delta[labels==group]
        draws=rng.integers(0,len(values),size=(replicates,len(values)))
        samples+=values[draws].sum(axis=1)/len(delta)
    q=np.quantile(samples,[.025,.975,.00625,.99375])
    return dict(reference=reference,controller=controller,metric=metric,family=family,n_worlds=len(delta),
        reference_mean=float(a.mean()),controller_mean=float(b.mean()),delta=float(delta.mean()),
        relative_delta=float(delta.mean()/a.mean()) if a.mean()!=0 else None,
        ci95_low=float(q[0]),ci95_high=float(q[1]),ci9875_low=float(q[2]),ci9875_high=float(q[3]),
        fraction_better=float(np.mean(delta<0)))


def plots(out,frame,frozen,pairs,worlds):
    out.mkdir(exist_ok=False)
    selected=frozen["selected"]
    relevant=[p for p in pairs if p["comparison"]=="retuned_ablation" and p["metric"]=="nIAE_rad" and p["family"]=="all"]
    fig,ax=plt.subplots(figsize=(8,4))
    means=np.array([r["delta"] for r in relevant]); lo=np.array([r["ci9875_low"] for r in relevant]); hi=np.array([r["ci9875_high"] for r in relevant])
    ax.errorbar(means,np.arange(len(means)),xerr=np.vstack([means-lo,hi-means]),fmt="o",capsize=4)
    ax.axvline(0,color="black",linewidth=1); ax.set(yticks=np.arange(len(means)),yticklabels=VARIANTS[1:],
        xlabel="Ablation minus full Bio: nIAE (rad); 98.75% paired intervals",title="Retuned mechanism ablations | frozen independent worlds")
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/"ablation_intervals.png",dpi=170);plt.close(fig)
    names=[selected["full"],selected["best_classical"],selected["no_fast"],selected["no_slow"],selected["no_competition"],selected["swap"]]
    traces={name:np.load(out.parent/"trajectories"/(name+".npz")) for name in names}
    t=np.asarray(worlds["t"])
    initial=np.asarray(worlds["initial"])
    target=np.asarray(worlds["target"])
    for family in ["step","tracking","disturbance"]:
        # Prespecified diagnostic: worst full-Bio error in each family, never selects policies.
        d=frame[(frame.controller==selected["full"]) & (frame.family==family)]
        worst=d.loc[d.nIAE_rad.idxmax()]
        j=worlds["ids"].index(worst.scenario_id)
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        axes[0,0].plot(t,np.rad2deg(np.unwrap(target[:,j])-initial[j]),"k--",label="target")
        for name,tr in traces.items():
            axes[0,0].plot(t,np.rad2deg(np.unwrap(tr["theta"][:,j])-initial[j]),label=name.split("_opt")[0])
            axes[0,1].plot(t,np.rad2deg(tr["error"][:,j]))
            axes[1,0].plot(t,tr["command"][:,j])
        for key in ["fast","slow","right","left"]:
            axes[1,1].plot(t,traces[selected["full"]][key][:,j],label=key)
        for ax,label in zip(axes.flat,["Heading change (deg)","Error (deg)","Limited command","Full Bio activity"]):
            ax.set(xlabel="Time (s)",ylabel=label);ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8);axes[1,1].legend()
        fig.suptitle(f"Independent {family} | full Bio worst error: {worst.scenario_id}")
        fig.tight_layout();fig.savefig(out/(family+"_worst.png"),dpi=160);plt.close(fig)
    for tr in traces.values():tr.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);args=parser.parse_args()
    root=args.out; test=root/"confirmation"
    if not (test/"complete.json").exists():raise RuntimeError("Confirmation incomplete")
    frozen=json.loads((root/"frozen.json").read_text(encoding="utf-8"));selected=frozen["selected"]
    frame=pd.read_csv(test/"metrics.csv")
    summary=aggregate(frame);save_csv(test/"summary.csv",summary)
    dev=pd.read_csv(root/"development_metrics.csv")
    save_csv(root/"development_summary.csv",aggregate(dev))
    comparisons=[]
    for v in VARIANTS[1:]:
        comparisons += [("direct_phase2","bio_phase2",v+"_direct"),
                        ("direct_refit",selected["full"],v+"_direct_refit"),
                        ("retuned_ablation",selected["full"],selected[v])]
    for v in ["pid","dual","leadlag","lqr"]:
        comparisons.append(("bio_vs_classical",selected[v],selected["bio"]))
    for v in ["mlp","gru"]:
        comparisons.append(("bio_vs_neural",selected[v],selected["bio"]))
    specs=[("nIAE_rad","all"),("nIAE_rad","step"),("nIAE_rad","tracking"),("nIAE_rad","disturbance"),
           ("overshoot_rad","step"),("restricted_settle_s","step"),("restricted_settle_s","disturbance"),
           ("action_TV","all"),("failure","all")]
    pairs=[]
    for comparison,ref,name in comparisons:
        for metric,family in specs:
            row=paired_interval(frame,ref,name,metric,family)
            row["comparison"]=comparison;pairs.append(row)
    save_csv(test/"paired_statistics.csv",pairs)
    mechanism={}
    for v in VARIANTS[1:]:
        r=next(r for r in pairs if r["comparison"]=="retuned_ablation" and r["controller"]==selected[v] and r["metric"]=="nIAE_rad" and r["family"]=="all")
        supported=r["relative_delta"]>=.05 and r["ci9875_low"]>0
        mechanism[v]=dict(limited_search_contribution_supported=bool(supported),relative_error_increase=r["relative_delta"],
            delta=r["delta"],simultaneous_interval=[r["ci9875_low"],r["ci9875_high"]])
    ref=selected["best_classical"]
    primary=[r for r in pairs if r["reference"]==ref and r["controller"]==selected["bio"]]
    get=lambda metric,family="all":next(r for r in primary if r["metric"]==metric and r["family"]==family)
    error=get("nIAE_rad");fail=get("failure");tv=get("action_TV");over=get("overshoot_rad","step")
    times=[get("restricted_settle_s",f) for f in ["step","disturbance"]]
    passes=bool(error["relative_delta"]<=-.1 and error["ci95_high"]<0 and fail["delta"]<=.02
        and tv["controller_mean"]<=tv["reference_mean"]*1.1 and over["delta"]<=np.deg2rad(3)
        and all(r["delta"]<=.2 for r in times))
    conclusion=dict(mechanisms=mechanism,bio_superiority=passes,reference_selected_on_development=ref,
        bio_relative_error_delta=error["relative_delta"],bio_error_delta_interval=[error["ci95_low"],error["ci95_high"]],
        scope="These interventions support or fail to support architectural necessity within finite search and this engineering domain; not biological necessity or true connectome value.")
    save_json(test/"conclusion.json",conclusion)
    failures=frame[frame.failure].astype(object)
    save_json(test/"failures.json",failures.where(pd.notna(failures),None).to_dict(orient="records"))
    # Report optimization-seed variability separately from paired-world intervals.
    allrows=pd.DataFrame(summary);overall=allrows[allrows.family=="all"]
    variability=[]
    for v in VARIANTS+["pid","dual","leadlag","lqr"]:
        names=[e["name"] for e in frozen["controllers"] if e["kind"]==v and e["source"]=="phase3_refit"]
        x=overall[overall.controller.isin(names)]
        variability.append(dict(kind=v,optimizer_runs=len(x),mean_test_nIAE=float(x.nIAE_rad.mean()),
            sd_test_nIAE=float(x.nIAE_rad.std(ddof=1)),range_test_nIAE=[float(x.nIAE_rad.min()),float(x.nIAE_rad.max())]))
    save_json(test/"optimizer_seed_variability.json",variability)
    plots(test/"plots",frame,frozen,pairs,json.loads((test/"scenarios.json").read_text(encoding="utf-8")))
    index={r["controller"]:r for r in summary if r["family"]=="all"}
    lines=["# Phase 3 一次性确认结果","",f"冻结时间：{frozen['date']}。144 个新独立基础世界，每任务族 48 个。主线与消融均由开发集选择，测试后无参数或选择规则修改。",
        "", "| 控制器 | nIAE rad | 连续跟踪 MAE rad | 阶跃超调 rad | 阶跃截断稳定 s | 扰动截断恢复 s | 动作 TV | 失败率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    reporting=[("Bio (selected)",selected["bio"]),("Bio Phase2 frozen","bio_phase2")]
    reporting += [(v+" refit",selected[v]) for v in VARIANTS[1:]]
    reporting += [(v,selected[v]) for v in ["pid","dual","leadlag","lqr","mlp","gru"]]
    for label,name in reporting:
        r=index[name]
        lines.append(f"| {label} | {r['nIAE_rad']:.6f} | {r['tracking_MAE_rad']:.6f} | {r['step_overshoot_rad']:.4f} | {r['step_restricted_settle_s']:.3f} | {r['disturbance_restricted_recovery_s']:.3f} | {r['action_TV']:.3f} | {r['failures']}/144 |")
    lines += ["","| 消融 | 直接消融 Phase2 ΔnIAE | 直接消融 refit ΔnIAE | 重新整定 ΔnIAE | 98.75% 世界配对区间 | 重新整定误差增幅 |", "|---|---:|---:|---:|---|---:|"]
    for v in VARIANTS[1:]:
        pick=lambda typ:next(r for r in pairs if r["comparison"]==typ and r["metric"]=="nIAE_rad" and r["family"]=="all" and r["controller"]==(selected[v] if typ=="retuned_ablation" else v+("_direct" if typ=="direct_phase2" else "_direct_refit")))
        a,b,r=[pick(typ) for typ in ["direct_phase2","direct_refit","retuned_ablation"]]
        lines.append(f"| {v} | {a['delta']:+.6f} | {b['delta']:+.6f} | {r['delta']:+.6f} | [{r['ci9875_low']:+.6f}, {r['ci9875_high']:+.6f}] | {100*r['relative_delta']:+.1f}% |")
    lines += ["",f"Bio 对开发集预选最强经典参照 {ref} 的相对误差差为 {100*error['relative_delta']:+.1f}%，ΔnIAE 95% 区间 [{error['ci95_low']:+.6f}, {error['ci95_high']:+.6f}]；预设联合优越性判据通过：{passes}。",
        "", "统计以场景基础世界配对、任务族内重采样 5000 次；四项消融主误差使用 Bonferroni 98.75% 区间，其余区间为描述性 95%。模型/优化种子不充当独立世界。",
        "零观测失败时，普通 bootstrap 失败率区间会退化为零；这不证明真实失败风险为零。",
        "稳定/恢复截断均值把未收敛世界记为剩余时域上限，同时在 summary.csv 报告未收敛比例和成功条件均值，不删除失败世界。",
        "", "结论限于本工程结构、明示搜索边界及计算预算。直接消融衡量现有参数依赖；重新整定消融衡量有限预算下替代能力，不构成跨模型类别的不可替代性证明。",
        "未运行 MaleCNS 拓扑消融，未使用真实突触权重。所有失败、参数、权重、搜索历史、冻结协议及完整测试轨迹保留。"]
    (test/"result.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(conclusion,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
