"""E6 trajectory diagnosis, paired uncertainty and explicitly censored recovery."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .e3_metrics import sustained_delay
from .e5_analysis import paired, METRICS
from .e6_control import ROOT


def trajectory_diagnostics(a, b, w):
    n = min(len(a["time"]),len(b["time"]))
    t = a["time"][:n]
    fault = (t>=w["onset"])&(t<w["release"])
    post = t>=w["release"]
    leg = w["leg"]
    healthy = [i for i in range(4) if i!=leg]
    channel = int(w["mode"]=="prop_loss")
    eta = a["eta"][:n,leg+(4 if channel else 0)]
    raw_delta = a["raw"][:n]-b["raw"][:n]
    filtered_delta = a["filtered"][:n]-b["filtered"][:n] if "filtered" in a and "filtered" in b else None
    corr_delta = a["correction"][:n]-b["correction"][:n]
    difference = np.linalg.norm(corr_delta.reshape(n,8),axis=1)
    close = (np.abs(a["error"][:n]-b["error"][:n])<=.05)&(np.abs(a["speed_error"][:n]-b["speed_error"][:n])<=.03)
    recovery,censored = sustained_delay(t,close,w["release"],6.4,.20)
    command_delay,command_censored = sustained_delay(t,difference>=.05,w["onset"],w["release"],.10)
    exit_delay,exit_censored = sustained_delay(t,difference<=.05,w["release"],6.4,.20)
    action = a["action"][:n]
    coord = fault&(action>=17)
    hypothetical = ((action-17)%8)//2
    chosen_channel = (action-17)%2
    # E5 offsets enumerate prop_loss first, brake_loss second.
    target_channel = int(w["mode"]=="brake_loss")
    near_release = (t>=w["release"]-.2)&(t<w["release"])
    return dict(paired_recovery_delay=recovery,paired_recovery_censored=censored,
        command_response_delay=command_delay,command_response_censored=command_censored,
        command_exit_delay=exit_delay,command_exit_censored=exit_censored,
        command_exit_eligible=bool((difference[near_release]>.05).any()),
        paired_recovery_restricted_delay=recovery if not censored else 6.4-w["release"],
        fault_eta_mean=float(eta[fault].mean()),post_eta_mean=float(eta[post].mean()),
        post_deficit_seconds=float(.02*(eta[post]<.82).sum()),
        healthy_channel_command_delta=float(raw_delta[fault][:,healthy,channel].mean()),
        impaired_channel_command_delta=float(raw_delta[fault,leg,channel].mean()),
        healthy_filtered_channel_delta=float(filtered_delta[fault][:,healthy,channel].mean()) if filtered_delta is not None else np.nan,
        impaired_filtered_channel_delta=float(filtered_delta[fault,leg,channel].mean()) if filtered_delta is not None else np.nan,
        fault_correction_difference=float(difference[fault].mean()),
        post_correction_difference=float(difference[post].mean()),
        coordinated_fraction=float((action[fault]>=17).mean()),
        matching_leg_channel_fraction=float(((hypothetical[coord]==leg)&(chosen_channel[coord]==target_channel)).mean()) if coord.any() else np.nan,
        paired_post_heading_distance_iae=float(.02*np.abs(a["error"][:n][post]-b["error"][:n][post]).sum()))


def diagnose_e5(out):
    """One fixed E5 seed, all 16 development conditions; descriptive, no new model selection."""
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    source = ROOT/"go2_e5_continuous_dev_20261104_01"
    cases = json.loads((source/"worlds.json").read_text())
    rows = []
    for method in ("current","efficacy","routing","heuristic"):
        for w in cases:
            directory = source/"traces"/method/"3501"
            with np.load(directory/f"{w['base_id']:03d}_1.npz") as a, np.load(directory/f"{w['base_id']:03d}_0.npz") as b:
                rows.append(dict(method=method,seed=3501,base_id=w["base_id"],mode=w["mode"],
                    family=w["family"],**trajectory_diagnostics(a,b,w)))
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"e5_trajectory_diagnosis.csv",index=False)
    frame.groupby("method").mean(numeric_only=True).to_csv(out/"e5_diagnosis_summary.csv")
    (out/"protocol.json").write_text(json.dumps(dict(source=str(source),seed=3501,
        episodes_read=len(rows)*2,descriptive_only=True,confirmation_used=False,
        command_threshold=.05,command_hold_seconds=.10,
        recovery_thresholds=dict(heading=.05,speed=.03,hold_seconds=.20)),indent=2),encoding="utf-8")
    print(frame.groupby("method")[["fault_eta_mean","post_eta_mean","post_deficit_seconds","post_correction_difference","paired_recovery_delay"]].mean().to_string(),flush=True)


def analyze(out):
    out = Path(out)
    frame = pd.read_csv(out/"episodes.csv")
    worlds = {w["base_id"]:w for w in json.loads((out/"worlds.json").read_text())}
    keys = ["method","seed","base_id"]
    nominal = frame[frame.hidden==0].set_index(keys)
    fault = frame[frame.hidden==1].copy()
    for metric in METRICS:
        fault["excess_"+metric] = fault[metric].to_numpy()-nominal[metric].reindex(pd.MultiIndex.from_frame(fault[keys])).to_numpy()
    rows = []
    for r in fault.to_dict("records"):
        directory = out/"traces"/r["method"]/str(r["seed"])
        with np.load(directory/f"{r['base_id']:03d}_1.npz") as a,np.load(directory/f"{r['base_id']:03d}_0.npz") as b:
            rows.append(dict(**{k:r[k] for k in keys},**trajectory_diagnostics(a,b,worlds[r["base_id"]])))
    fault = fault.merge(pd.DataFrame(rows),on=keys)
    fault.to_csv(out/"fault_with_nominal.csv",index=False)
    numeric = [c for c in fault.select_dtypes(include=[np.number,bool]) if c not in ("seed","base_id","hidden","leg")]
    fault.groupby("method")[numeric].mean().to_csv(out/"summary_faults.csv")
    fault.groupby(["method","seed"])[numeric].mean().to_csv(out/"by_seed.csv")
    fault.groupby(["method","family","mode"])[numeric].mean().to_csv(out/"by_condition.csv")
    nominal.reset_index().groupby("method")[list(METRICS)+["fall","max_tilt","saturation_fraction","policy_us","tracker_us"]].mean().to_csv(out/"summary_nominal.csv")
    comparisons = [("hold_action","closed_action"),("hold_eta","closed_eta"),
        ("closed_action","closed_eta"),("hold_action","hold_eta"),
        ("e5_current","closed_action"),("e5_current","closed_eta")]
    guarded_pairs=[("guard_hold_action","guard_closed_action"),("guard_hold_eta","guard_closed_eta"),
        ("guard_closed_action","guard_closed_eta")]
    primary_pairs=guarded_pairs if "guard_closed_action" in set(fault.method) else comparisons[:3]
    comparisons += guarded_pairs+[("e5_current","guard_closed_action"),("e5_current","guard_closed_eta"),
        ("closed_action","guard_closed_action"),("closed_eta","guard_closed_eta")]
    all_metrics = list(METRICS[:4])+["excess_"+m for m in METRICS[:4]]+[
        "paired_recovery_restricted_delay","paired_recovery_censored"]
    intervals = []
    for ref, cand in comparisons:
        if ref not in set(fault.method) or cand not in set(fault.method): continue
        for metric in all_metrics:
            primary = (ref,cand) in primary_pairs and metric in ("excess_fault_heading_iae","recovery_heading_iae")
            intervals.append(dict(**paired(fault,ref,cand,metric,1-.05/6 if primary else .95),primary=primary))
        for metric in METRICS[:4]:
            intervals.append(dict(**paired(frame[frame.hidden==0],ref,cand,metric),primary=False,healthy=True))
    pd.DataFrame(intervals).to_csv(out/"paired_intervals.csv",index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = list(dict.fromkeys(frame.method))
    fig,axes = plt.subplots(2,3,figsize=(15,8),layout="constrained")
    metrics = list(METRICS[:4])+["excess_fault_heading_iae","paired_recovery_restricted_delay"]
    for ax,metric in zip(axes.flat,metrics):
        for i,m in enumerate(order):
            values = fault[fault.method==m].groupby("seed")[metric].mean()
            ax.barh(i,values.mean(),color="#8eafc0")
            ax.scatter(values,np.full(len(values),i),s=16,c="#193f53",zorder=3)
        ax.set_yticks(range(len(order)),order);ax.invert_yaxis();ax.set_title(metric)
        ax.grid(axis="x",alpha=.2)
    fig.suptitle("E6 continuous MuJoCo; lower is better; dots = paired model/base seeds")
    fig.savefig(out/"continuous_results.png",dpi=150);plt.close(fig)
    print(fault.groupby("method")[list(METRICS[:4])+["excess_fault_heading_iae","paired_recovery_censored"]].mean().to_string(),flush=True)


def label_diagnostics(directory):
    directory = Path(directory)
    anchors = pd.read_csv(directory/"anchors.csv")
    rows=[]
    for base,g in anchors.groupby("base_id"):
        with np.load(directory/"branches"/f"{base:03d}.npz") as z:
            for r in g.to_dict("records"):
                held = z[r["tag"]+"_hold"][:,0]
                closed = z[r["tag"]+"_closed"][:,0]
                old, new = int(held.argmin()),int(closed.argmin())
                rows.append(dict(**r,held_best=old,closed_best=new,different_best=old!=new,
                    closed_cost_of_held_choice=float(closed[old]-closed[new]),
                    closed_available_gain=float(closed[0]-closed[new]),
                    held_available_gain=float(held[0]-held[old])))
    pd.DataFrame(rows).to_csv(directory/"label_diagnostics.csv",index=False)
    print(pd.DataFrame(rows).groupby("anchor")[["different_best","closed_cost_of_held_choice","closed_available_gain","held_available_gain"]].mean().to_string(),flush=True)


def plot_failure(out):
    """Select worst paired recovery distance transparently, without model changes."""
    out=Path(out)
    frame=pd.read_csv(out/"fault_with_nominal.csv")
    target="guard_closed_eta" if "guard_closed_eta" in set(frame.method) else "closed_eta"
    candidates=frame[frame.method==target]
    worst=candidates.sort_values("paired_post_heading_distance_iae",ascending=False).iloc[0]
    seed,base=int(worst.seed),int(worst.base_id)
    cases={w["base_id"]:w for w in json.loads((out/"worlds.json").read_text())}
    w=cases[base]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,1,figsize=(11,11),sharex=True,layout="constrained")
    selected=[m for m in ("e5_current","closed_action","closed_eta","guard_closed_action","guard_closed_eta") if m in set(frame.method)]
    for method in selected:
        folder=out/"traces"/method/str(seed)
        with np.load(folder/f"{base:03d}_1.npz") as a,np.load(folder/f"{base:03d}_0.npz") as b:
            t=a["time"]
            axes[0].plot(t,np.abs(a["error"]),label=method)
            axes[1].plot(t,np.abs(a["speed_error"]),label=method)
            eta=a["eta"][:,w["leg"]+(4 if w["mode"]=="prop_loss" else 0)]
            axes[2].plot(t,eta,label=method)
            difference=np.linalg.norm((a["correction"]-b["correction"]).reshape(len(t),8),axis=1)
            axes[3].plot(t,difference,label=method)
    for ax,label in zip(axes,["absolute heading error (rad)","absolute speed error (m/s)","estimated impaired-channel efficacy","correction distance from own healthy run"]):
        ax.axvspan(w["onset"],w["release"],color="grey",alpha=.12)
        ax.axvline(w["release"],color="grey",linestyle="--")
        ax.set_ylabel(label);ax.grid(alpha=.2)
    axes[0].legend(ncol=4,fontsize=9)
    axes[3].set_xlabel("time (s)")
    fig.suptitle(f"Descriptive worst {target} paired recovery heading distance: seed {seed}, world {base}, {w['mode']}")
    fig.savefig(out/"recovery_case.png",dpi=150);plt.close(fig)
    (out/"recovery_case_selection.json").write_text(json.dumps(dict(seed=seed,base_id=base,
        selection="largest closed_eta paired_post_heading_distance_iae; descriptive only"),indent=2),encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["diagnose-e5","analyze","labels","plot-case"])
    p.add_argument("--out",required=True)
    a=p.parse_args()
    {"diagnose-e5":diagnose_e5,"analyze":analyze,"labels":label_diagnostics,"plot-case":plot_failure}[a.command](a.out)
