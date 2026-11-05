"""E7 paired descriptive analysis; no implicit E6 test family or model selection."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .e5_analysis import METRICS, paired
from .e6_analysis import trajectory_diagnostics


def analyze(out,inputs):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    frames = []
    cases = None
    for source in map(Path,inputs):
        worlds = json.loads((source/"worlds.json").read_text())
        if cases is not None and cases!=worlds:
            raise ValueError("Paired analyses require identical worlds")
        cases = worlds
        frame = pd.read_csv(source/"episodes.csv")
        frame["run"] = str(source)
        frames.append(frame)
    frame = pd.concat(frames,ignore_index=True)
    keys = ["method","seed","base_id"]
    assert not frame.duplicated(keys+["hidden"]).any()
    frame.to_csv(out/"episodes.csv",index=False)
    (out/"worlds.json").write_text(json.dumps(cases,indent=2),encoding="utf-8")
    worlds = {w["base_id"]:w for w in cases}
    healthy = frame[frame.hidden==0].set_index(keys)
    fault = frame[frame.hidden==1].copy()
    for metric in METRICS:
        fault["excess_"+metric] = fault[metric].to_numpy()-healthy[metric].reindex(pd.MultiIndex.from_frame(fault[keys])).to_numpy()
    rows = []
    for r in fault.to_dict("records"):
        directory = Path(r["run"])/"traces"/r["method"]/str(r["seed"])
        with np.load(directory/f"{r['base_id']:03d}_1.npz") as a,np.load(directory/f"{r['base_id']:03d}_0.npz") as b:
            w = worlds[r["base_id"]]
            extra = {}
            n = min(len(a["time"]),len(b["time"]))
            t = a["time"][:n]
            channel = int(w["mode"]=="prop_loss")
            for name,mask in [("fault",(t>=w["onset"])&(t<w["release"])),("post",t>=w["release"])]:
                extra[name+"_excitation_delta"] = float((a["excitation"][:n]-b["excitation"][:n])[mask,w["leg"],channel].mean())
                extra[name+"_eta_delta"] = float((a["eta"][:n]-b["eta"][:n])[mask,w["leg"]+4*channel].mean())
                extra[name+"_offset_norm"] = float(np.linalg.norm(a["correction"][:n][mask].reshape(-1,8),axis=1).mean())
            rows.append(dict(**{k:r[k] for k in keys},**trajectory_diagnostics(a,b,w),**extra))
    fault = fault.merge(pd.DataFrame(rows),on=keys)
    fault.to_csv(out/"fault_with_nominal.csv",index=False)
    numeric = [c for c in fault.select_dtypes(include=[np.number,bool]) if c not in ("seed","base_id","hidden","leg")]
    for name,group in [("summary_faults",["method"]),("by_seed",["method","seed"]),
                       ("by_condition",["method","family","mode"]),("by_seed_condition",["method","seed","family","mode"])]:
        fault.groupby(group)[numeric].mean().to_csv(out/(name+".csv"))
    healthy.reset_index().groupby("method")[[*METRICS,"fall","max_tilt","saturation_fraction","policy_us"]].mean().to_csv(out/"summary_healthy.csv")
    intervals = []
    candidates = [m for m in frame.method.unique() if m.startswith("e7_")]
    all_metrics = list(METRICS[:4])+["excess_"+m for m in METRICS[:4]]+[
        "paired_recovery_restricted_delay","paired_recovery_censored"]
    comparisons = [(r,c) for r in ("closed_action","e5_current","heuristic") for c in candidates]
    if "e7_short" in candidates and "e7_long" in candidates:
        comparisons.append(("e7_short","e7_long"))
    if "e7_revised_long" in candidates:
        comparisons.append(("e7_long","e7_revised_long"))
    for ref,cand in comparisons:
        for metric in all_metrics:
            intervals.append(dict(**paired(fault,ref,cand,metric),healthy=False,descriptive=True))
        for metric in METRICS[:4]:
            intervals.append(dict(**paired(frame[frame.hidden==0],ref,cand,metric),healthy=True,descriptive=True))
    pd.DataFrame(intervals).to_csv(out/"paired_intervals.csv",index=False)
    # Independent manual check of one paired recovery run, not a repeated dynamics audit.
    r = fault.iloc[0]
    path = Path(r.run)/"traces"/r.method/str(r.seed)
    with np.load(path/f"{r.base_id:03d}_1.npz") as a,np.load(path/f"{r.base_id:03d}_0.npz") as b:
        t = a["time"]
        close = (np.abs(a["error"]-b["error"])<=.05)&(np.abs(a["speed_error"]-b["speed_error"])<=.03)
        eligible = np.flatnonzero((t>=worlds[r.base_id]["release"])&(t<6.4))
        starts = [i for i in eligible if i+9<len(t) and t[i+9]<6.4 and close[i:i+10].all()]
        censored = not bool(starts)
        assert censored==bool(r.paired_recovery_censored)
        if starts:
            assert abs(t[starts[0]]-worlds[r.base_id]["release"]-r.paired_recovery_delay)<1e-12
    (out/"analysis_protocol.json").write_text(json.dumps(dict(inputs=inputs,
        stage="development only",confidence=.95,bootstrap_draws=10000,
        sampling_units="paired model-source seed and base world; not time steps or branches",
        all_intervals_descriptive=True,recovery_sample_checked=True,
        censoring_endpoint=6.4,primary_confirmation_family=None),indent=2),encoding="utf-8")
    plot_summary(out,fault)
    plot_cases(out,fault,worlds)
    print(fault.groupby("method")[[*METRICS[:4],"excess_fault_heading_iae","paired_recovery_censored"]].mean().to_string(),flush=True)


def plot_summary(out,fault):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [*METRICS[:4],"excess_fault_heading_iae","paired_recovery_censored"]
    order = list(fault.method.unique())
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout="constrained")
    for ax,metric in zip(axes.flat,metrics):
        for i,method in enumerate(order):
            values = fault[fault.method==method].groupby("seed")[metric].mean()
            ax.barh(i,values.mean(),color="#9cb9c4")
            ax.scatter(values,np.full(len(values),i),color="#163f53",zorder=3)
        ax.set_yticks(range(len(order)),order)
        ax.invert_yaxis()
        ax.set_title(metric)
        ax.grid(axis="x",alpha=.2)
    fig.suptitle("E7 development only; lower is better; two dots are model/trunk source seeds")
    fig.savefig(out/"development_results.png",dpi=150)
    plt.close(fig)


def plot_cases(out,fault,worlds):
    """Three task/mode cases: censored first, then largest paired heading distance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    target = "e7_revised_long" if "e7_revised_long" in set(fault.method) else "e7_long"
    chosen = []
    for family,mode in [("reversal","prop_loss"),("turn_start","prop_loss"),("reversal","brake_loss")]:
        subset = fault[(fault.method==target)&(fault.family==family)&(fault["mode"]==mode)]
        censored = subset[subset.paired_recovery_censored]
        pool = censored if len(censored) else subset
        r = pool.sort_values("paired_post_heading_distance_iae",ascending=False).iloc[0]
        w = worlds[r.base_id]
        fig,axes = plt.subplots(5,1,figsize=(12,12),sharex=True,layout="constrained")
        for index,method in enumerate(("closed_action","e5_current","e7_long","e7_short","e7_revised_long")):
            row = fault[(fault.method==method)&(fault.seed==r.seed)&(fault.base_id==r.base_id)]
            if row.empty:
                continue
            path = Path(row.iloc[0].run)/"traces"/method/str(r.seed)
            with np.load(path/f"{r.base_id:03d}_1.npz") as a,np.load(path/f"{r.base_id:03d}_0.npz") as b:
                t = a["time"]
                color = f"C{index}"
                axes[0].plot(t,a["error"],label=method,color=color)
                axes[0].plot(t,b["error"],alpha=.35,linestyle="--",color=color)
                axes[1].plot(t,a["speed_error"],label=method,color=color)
                axes[1].plot(t,b["speed_error"],alpha=.35,linestyle="--",color=color)
                axes[2].step(t,a["action"],where="post",label=method,color=color)
                axes[3].plot(t,np.linalg.norm(a["correction"].reshape(len(t),8),axis=1),label=method,color=color)
                axes[4].plot(t,a["eta"][:,w["leg"]+(4 if mode=="prop_loss" else 0)],label=method,color=color)
                if method==target:
                    np.savez_compressed(out/f"response_{family}_{mode}.npz",**{f"fault_{k}":a[k] for k in a.files},
                        **{f"healthy_{k}":b[k] for k in b.files})
        for ax,label in zip(axes,["heading error (rad)","speed error (m/s)","candidate index","offset norm","impaired-channel eta (diagnostic)"]):
            ax.set_ylabel(label)
            ax.axvspan(w["onset"],w["release"],color="grey",alpha=.12)
            ax.grid(alpha=.2)
        axes[0].legend(ncol=3,fontsize=8)
        axes[-1].set_xlabel("time (s); dashed = own healthy trajectory")
        fig.suptitle(f"Descriptive {target} recovery case (censored first): {family}/{mode}; seed {r.seed}, world {r.base_id}")
        fig.savefig(out/f"case_{family}_{mode}.png",dpi=140)
        plt.close(fig)
        # Actual S/P commands and filtered activity, separated by leg, for selected new policy.
        p = out/f"response_{family}_{mode}.npz"
        with np.load(p) as z:
            fig,axes = plt.subplots(4,2,figsize=(12,9),sharex=True,layout="constrained")
            for leg in range(4):
                for channel in range(2):
                    ax = axes[leg,channel]
                    for hidden,prefix in [(1,"fault"),(0,"healthy")]:
                        ax.plot(z[prefix+"_time"],z[prefix+"_raw"][:,leg,channel],label=prefix+" command")
                        ax.plot(z[prefix+"_time"],z[prefix+"_filtered"][:,leg,channel],linestyle="--",label=prefix+" filtered")
                    ax.axvspan(w["onset"],w["release"],color="grey",alpha=.12)
                    ax.set_title(f"leg {leg}{' impaired' if leg==w['leg'] else ''} / {'S' if channel==0 else 'P'}")
                    ax.grid(alpha=.2)
            axes[0,0].legend(fontsize=7,ncol=2)
            fig.suptitle("Actual commands and physical filtered activity; activity is not energy")
            fig.savefig(out/f"commands_{family}_{mode}.png",dpi=140)
            plt.close(fig)
        chosen.append(dict(family=family,mode=mode,method=target,seed=int(r.seed),base_id=int(r.base_id),
            criterion="censored cases first if present, then largest paired recovery heading distance within this task/mode"))
    (out/"case_selection.json").write_text(json.dumps(chosen,indent=2),encoding="utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True)
    p.add_argument("--inputs",nargs="+",required=True)
    a = p.parse_args()
    analyze(a.out,a.inputs)
