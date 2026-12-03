"""Paper rendering hook. Paths to trajectories are relative to the extracted supplement."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FULL = "flynav_core_v2"
FAMILIES = ("static_clutter","competing_walls","dynamic_crossing","returning_and_rear","dense_mixed")
LABEL = {FULL:"DrosoNav", "flynav_core":"Base (905p)", "gru_m2_matched":"GRU (1.2k)",
         "gru_m2_large":"GRU (30k)", "gru_m2_maxpool_large":"MaxPool GRU","cfc_m2_matched":"CfC",
         "astar_dynamic_mppi":"MPPI 384","astar_dynamic_mppi_64":"MPPI 64","astar_dwa":"A* DWA","apf":"APF",
         "v2_no_aperture_corridor":"No aperture/corridor","v2_undirected_yield":"Undirected yield",
         "v2_global_clamp":"Global clamp","v2_no_intent_no_mutual_inhib":"No intent or mutual inhibition",
         "v2_no_pfl3":"Linear PFL3","v2_no_mutual_inhib":"No mutual inhibition","v2_no_self_excit":"No self-excitation",
         "flynav_core_v2_randinit":"Random-init DrosoNav","track_attn_gru_m2":"Track-attention GRU",
         "gru_m2_matched_bc_only":"GRU (1.2k), BC","gru_m2_matched_bc_ppo":"GRU (1.2k), BC+PPO",
         "gru_m2_maxpool_large_bc_only":"MaxPool GRU, BC","gru_m2_maxpool_large_bc_ppo":"MaxPool GRU, BC+PPO",
         "orca_3dlp":"ORCA 3D-LP","c3bf_qp_cal":"C3BF-QP",
         "flynav_core_v2_retrain_undirected_yield":"Retrained undirected",
         "flynav_core_v2_retrain_no_retreat_turn":"Retrained no retreat/turn",
         "flynav_core_v2_retrain_single_timescale":"Retrained single timescale"}


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def render_supplement(root, fig_dir, table_dir):
    root,fig_dir,table_dir=map(Path,(root,fig_dir,table_dir))
    fig_dir.mkdir(parents=True,exist_ok=True)
    table_dir.mkdir(parents=True,exist_ok=True)
    primary=load(root/"paper_primary.json")
    lesions=load(root/"t1_frozen_lesions_v2.json")["lesions"]
    cases=load(root/"t1_mechanism_cases_v2.json")["selected"]
    t2=load(root/"t2_supplementary_blind300.json")
    fig=plt.figure(figsize=(10,4.6),layout="constrained")
    outer=fig.add_gridspec(1,2,width_ratios=[1.15,1])
    ax=fig.add_subplot(outer[0]); grid=outer[1].subgridspec(2,2)
    cols=[("family",f) for f in FAMILIES]+[("pattern",p) for p in ("shifted_apertures","arc","rear")]
    data=[]; labels=[]
    def rate(v):
        return 100*v["passed"]/v["n"]
    p=primary["outcomes"]
    for k,row in p.items():
        if "_retrain_" in k:
            data.append([rate(row["all"])-rate(p[FULL]["all"])] +
                        [rate(row[c][j])-rate(p[FULL][c][j]) for c,j in cols])
            labels.append(LABEL[k])
    for k,row in lesions.items():
        labels.append(LABEL[k])
        data.append([row["paired"]["diff_pp"]]+[row[c][j]["paired"]["diff_pp"] for c,j in cols])
    vmax=max(1,np.abs(data).max())
    ax.imshow(data,vmin=-vmax,vmax=vmax,cmap="RdBu",aspect="auto")
    ax.set_yticks(range(len(data)),labels,fontsize=7)
    ax.set_xticks(range(9),["All","Static","Walls","Cross","Return","Dense","Apert.","Arc","Rear"],rotation=45,ha="right",fontsize=7)
    ax.axhline(2.5,color="black",lw=1)
    for y,row in enumerate(data):
        for x,v in enumerate(row):
            ax.text(x,y,f"{v:+.1f}",ha="center",va="center",fontsize=6,color="white" if abs(v)>.55*vmax else "black")
    ax.set_title("A   Paired passage difference (pp)\nRetrained: blind300   |   Frozen: heldout100",loc="left",fontsize=8)
    for col,(pattern,case) in enumerate(cases.items()):
        a=fig.add_subplot(grid[0,col]); b=fig.add_subplot(grid[1,col],sharex=a)
        a.set_title(f"{'B   ' if col==0 else ''}{pattern} · {case['case']}",fontsize=7)
        a.set_ylabel("Forward speed (m/s)"); b.set_ylabel("Withdrawal"); b.set_xlabel("Time (s)")
        for name,paths in case["methods"].items():
            method=name.removesuffix("_s101")
            with np.load(root/paths["trajectory"]) as d:
                line,=a.plot(d["time"],d["true_twist"][:,0],label=LABEL.get(method,method),lw=1)
            trace=load(root/paths["neural_trace"])
            if "upstream_withdrawal" in trace[0]:
                b.plot([t["time_s"] for t in trace],[t["upstream_withdrawal"] for t in trace],color=line.get_color(),lw=1)
        for panel in (a,b):
            panel.axvspan(*case["encounter"],color="gray",alpha=.14);panel.tick_params(labelsize=7)
        if col==0:
            a.legend(fontsize=6)
    fig.savefig(fig_dir/"fig_rss_mechanisms_combined.pdf",bbox_inches="tight")
    plt.close(fig)
    delay=load(root/"t1_delay_extended.json")["added_command_delay_ms"]
    extra=t2["heldout100_added_delay_steps"]
    sens=load(root/"t1_go2w_sensitivity_v2.json")["conditions"]
    fig,axs=plt.subplots(3,1,figsize=(3.48,5.7),layout="constrained",height_ratios=(1.25,1.25,1))
    for ax,series,title,unit in ((axs[0],delay,"A   Added command delay · frozen policies and planners",1),(axs[1],extra,"Added command delay · supplementary controls",20)):
        for name in next(iter(series.values())):
            x=sorted(int(k) for k,v in series.items() if name in v)
            v=[series[str(k)][name] for k in x]
            y=np.array([100*r["pass_rate"] for r in v])
            ci=np.array([r["ci95_pct"] for r in v]).T
            ax.errorbar(np.array(x)*unit,y,yerr=np.maximum(0,[y-ci[0],ci[1]-y]),label=LABEL.get(name,name),
                        fmt="-o",markersize=2,capsize=2,lw=1)
        ax.axvline(217,ls="--",lw=.8,color="gray");ax.set_ylim(-2,102);ax.set_title(title,fontsize=6.5,loc="left")
        ax.set_xticks([0,100,200,240,300]);ax.tick_params(labelsize=6)
        ax.text(217,2,"217",ha="right",fontsize=5,color="gray")
        ax.set_xlabel("Added command delay (ms)",fontsize=6);ax.set_ylabel("Safe passage (%)",fontsize=6)
        ax.legend(fontsize=4.8,ncol=2,loc="lower left",handlelength=1.4,frameon=False)
    ax=axs[2]
    values=np.array([[v[f"{FULL}_s{s}"]["passed"] for s in (101,202,303,404,505)] for v in sens.values()])
    im=ax.imshow(values.T,cmap="viridis",vmin=0,vmax=11,aspect="auto")
    ax.set_yticks(range(5),[101,202,303,404,505],fontsize=5.7);ax.set_ylabel("Training seed",fontsize=6)
    short=[k.replace("nominal","nom").replace("half_length_","L").replace("half_width_","W").replace("both_halves_","LW").replace("delay_","lag ").replace("cm","").replace("_","") for k in sens]
    ax.set_xticks(range(len(sens)),short,rotation=90,fontsize=5.5)
    ax.set_xlabel("Center and half-size offsets (cm), actuator lag (×)",fontsize=6)
    ax.set_title("B   912p Go2-W kinematic passage (of 11)",fontsize=6.5,loc="left")
    fig.colorbar(im,ax=ax,shrink=.85,ticks=(0,5,11)).ax.tick_params(labelsize=5.5)
    fig.savefig(fig_dir/"fig_rss_delay_transfer.pdf",bbox_inches="tight");plt.close(fig)

    def table(filename,caption,label,head,lines):
        spec="l"+"r"*(len(head)-1)
        body=[r"\begin{table*}[t]\centering",rf"\caption{{{caption}}}\label{{{label}}}",rf"\begin{{tabular}}{{{spec}}}",
              r"\toprule"," & ".join(head)+r" \\",r"\midrule",*lines,r"\bottomrule\end{tabular}\end{table*}"]
        (table_dir/filename).write_text("\n".join(body)+"\n",encoding="utf-8")
    def texrow(fields):
        return " & ".join(map(str,fields))+r" \\"
    rows=[]
    for name,d in p.items():
        a=d["all"]
        rows.append(texrow([LABEL.get(name,name),a["n"],a["passed"],*(f"{rate(d['family'][f]):.1f}" for f in FAMILIES),
                            f"{a['mean_min_clearance_mm']:.0f}",a["flags"]["timeout"],
                            f"{primary['locked_holm'][name]:.4g}" if name in primary["locked_holm"] else "--"]))
    rows.append(r"\midrule\multicolumn{11}{l}{Supplementary controlled comparisons (unadjusted empirical $p$)} \\")
    classical=load(root/"t1_classical_blind300.json")["methods"]
    for name,d in (classical|t2["blind300"]).items():
        a=d["all"]
        rows.append(texrow([LABEL[name],a["n"],a["passed"],*(f"{rate(d['family'][f]):.1f}" for f in FAMILIES),
                            f"{1000*a['mean_min_clearance_m']:.0f}",a["failure_flags"]["timeout"],
                            f"{d['paired']['p_empirical']:.4g}" if 'paired' in d else "--"]))
    table("table1_rss.tex","Blind300 safe passage and all-episode minimum clearance","tab:main",
          ["Policy","Trials","Pass","Static","Walls","Cross","Return","Dense","mm","TO","$p$"],rows)
    compute=load(root/"t1_compute_v2.json")
    rows=[texrow([LABEL.get(m,m).replace("_",r"\_"),d["n"],f"{d['mean_ms']:.3f}",f"{d['p95_ms']:.3f}",
                  f"{d['paired_12_mirror_wilcoxon']['p']:.4g}" if m!=FULL else "--"]) for m,d in compute["shared"].items()]
    table("table_compute.tex","Pilot24 shared inputs, single-core decision times","tab:compute",
          ["Controller","Ticks","Mean (ms)","P95 (ms)","Paired $p$"],rows)
