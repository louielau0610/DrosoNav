"""Physical E5 comparisons, paired nominal increments, recovery censoring and resource accounting."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .e3_metrics import sustained_delay

METRICS=("fault_heading_iae","recovery_heading_iae","fault_speed_iae","recovery_speed_iae",
         "early_heading_iae","early_speed_iae")


def paired(frame,reference,candidate,metric,confidence=.95):
    g=frame.groupby(["method","seed","base_id"])[metric].mean()
    a=g.loc[reference].unstack("base_id").sort_index().sort_index(axis=1)
    b=g.loc[candidate].unstack("base_id").reindex(index=a.index,columns=a.columns)
    delta=a.to_numpy()-b.to_numpy();s,w=delta.shape
    rng=np.random.default_rng(1244901)
    si=rng.integers(s,size=(10000,s));wi=rng.integers(w,size=(10000,w))
    means=delta[si[:,:,None],wi[:,None,:]].mean((1,2))
    lo,hi=np.quantile(means,[(1-confidence)/2,(1+confidence)/2])
    return dict(reference=reference,candidate=candidate,metric=metric,
        reference_mean=float(a.to_numpy().mean()),candidate_mean=float(b.to_numpy().mean()),
        benefit=float(delta.mean()),low=float(lo),high=float(hi),confidence=confidence,
        seed_wins=int((delta.mean(1)>0).sum()),seeds=s,base_worlds=w)


def analyze_control(out):
    out=Path(out);frame=pd.read_csv(out/"episodes.csv")
    worlds={w["base_id"]:w for w in json.loads((out/"worlds.json").read_text())}
    keys=["method","seed","base_id"]
    nominal=frame[frame.hidden==0].set_index(keys)
    fault=frame[frame.hidden==1].copy()
    for metric in METRICS:
        fault["excess_"+metric]=fault[metric].to_numpy()-nominal[metric].reindex(pd.MultiIndex.from_frame(fault[keys])).to_numpy()
    recovery=[];recruitment=[]
    for r in fault.to_dict("records"):
        path=out/"traces"/r["method"]/str(r["seed"])
        with np.load(path/f"{r['base_id']:03d}_1.npz") as a,np.load(path/f"{r['base_id']:03d}_0.npz") as b:
            size=min(len(a["time"]),len(b["time"]))
            time=a["time"][:size]
            close=(np.abs(a["error"][:size]-b["error"][:size])<=.05)&(np.abs(a["speed_error"][:size]-b["speed_error"][:size])<=.03)
            start=worlds[r["base_id"]]["release"]
            delay,censored=sustained_delay(time,close,start,6.4,.20)
            recovery.append(dict(method=r["method"],seed=r["seed"],base_id=r["base_id"],
                paired_recovery_delay=delay,paired_recovery_censored=censored))
            w=worlds[r["base_id"]];leg=w["leg"];healthy=[j for j in range(4) if j!=leg]
            active=(time>=w["onset"])&(time<w["release"])
            delta=a["raw"][:size]-b["raw"][:size]
            actions=a["action"][:size];coord=active&(actions>=17)
            hypothetical=((actions-17)%8)//2
            channel=(actions-17)%2
            nominal=(b["time"]>=.84)
            recruitment.append(dict(method=r["method"],seed=r["seed"],base_id=r["base_id"],
                healthy_P_delta=float(delta[active][:,healthy,1].mean()),
                healthy_S_delta=float(delta[active][:,healthy,0].mean()),
                fault_P_delta=float(delta[active,leg,1].mean()),fault_S_delta=float(delta[active,leg,0].mean()),
                coordinated_selection_fraction=float((actions[active]>=17).mean()),
                matching_leg_channel_fraction=float(((hypothetical[coord]==leg)&(channel[coord]==int(w["mode"]=="brake_loss"))).mean()) if coord.any() else np.nan,
                nominal_estimator_deficit_fraction=float((b["eta"][nominal]<.82).any(1).mean())))
    fault=fault.merge(pd.DataFrame(recovery),on=keys)
    pd.DataFrame(recruitment).to_csv(out/"recruitment_diagnostics.csv",index=False)
    fault.to_csv(out/"fault_with_nominal.csv",index=False)
    metric_list=list(METRICS)+["excess_"+m for m in METRICS]+["fall","max_tilt","selection_changes","paired_recovery_delay","paired_recovery_censored"]
    fault.groupby("method")[metric_list].mean().to_csv(out/"summary_faults.csv")
    fault.groupby(["method","seed"])[metric_list].mean().to_csv(out/"by_seed.csv")
    fault.groupby(["method","family","mode"])[metric_list].mean().to_csv(out/"by_condition.csv")
    frame[frame.hidden==0].groupby("method")[list(METRICS)+["fall","max_tilt"]].mean().to_csv(out/"summary_nominal.csv")
    methods=set(fault.method)
    comparisons=[]
    primary_refs=[m for m in ("current","short","long","efficacy") if m in methods]
    for reference,candidate in [(m,"routing") for m in primary_refs]+[("ff",m) for m in sorted(methods) if m!="ff"]:
        if reference not in methods or candidate not in methods:continue
        for metric in METRICS:
            primary=((reference in primary_refs and candidate=="routing") or (reference=="ff" and candidate=="current")) and metric in METRICS[:2]
            result=paired(fault,reference,candidate,metric,.995 if primary else .95)
            result["primary"]=primary;comparisons.append(result)
    pd.DataFrame(comparisons).to_csv(out/"paired_intervals.csv",index=False)
    secondary=[]
    for reference,candidate in (("current","short"),("current","long"),("current","efficacy"),("current","routing"),("ff","heuristic")):
        if reference not in methods or candidate not in methods:continue
        for metric in list(METRICS[:4])+["excess_fault_heading_iae","excess_recovery_heading_iae"]:
            secondary.append(paired(fault,reference,candidate,metric))
    pd.DataFrame(secondary).to_csv(out/"secondary_information_comparisons.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order=[m for m in ("ff","pooled","ter","current","short","long","efficacy","routing","heuristic","teacher") if m in methods]
    seeds=fault.groupby(["method","seed"])[list(METRICS)].mean()
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout="constrained")
    for ax,metric in zip(axes.flat,METRICS[:4]):
        for i,m in enumerate(order):
            value=seeds.loc[m][metric].to_numpy()
            ax.barh(i,value.mean(),color="#92aec2")
            ax.scatter(value,np.full(len(value),i),s=16,c="#183d58",zorder=3)
        ax.set_yticks(range(len(order)),order);ax.invert_yaxis();ax.set_title(metric+"; lower is better")
        ax.grid(axis="x",alpha=.2)
    fig.suptitle("E5 continuous MuJoCo feedback; dots = model/base-policy seeds")
    fig.savefig(out/"continuous_results.png",dpi=160);plt.close(fig)
    (out/"analysis_complete.json").write_text(json.dumps(dict(episodes=len(frame),
        falls=int(frame.fall.sum()),training_performed=False),indent=2),encoding="utf-8")
    print(fault.groupby("method")[list(METRICS[:4])+["paired_recovery_censored"]].mean().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True)
    analyze_control(p.parse_args().out)
