"""Summarize the local renewal experiments and verify the archived counterfactuals."""
import argparse

import numpy as np

from channel_competition.native_memory import WEIGHT
from channel_competition.renewal_confirmation import first_opening
from channel_competition.renewal_window import (
    DEADLINE, DECISIONS, DONOR, DRAWS, DT, EVIDENCE, MATCHED_GATE, PATHS, REPORT, RUN, STEP, STREAMS, WIDTH,
    matched_jobs, plan, pulse_jobs, read, reference, save_json, trajectory, verify_branch)

MODES = ("native","hold","refresh")


def outcome(row):
    return dict(safe_110=bool(row["safe"] and row["time_s"]<=110),safe_180=bool(row["safe"]),
                time_s=row["time_s"],wall1_s=row["passages"]["wall_1"]["first_tail_clear_s"],
                wall1_reentries=row["passages"]["wall_1"]["reentries"],two_walls_s=row["two_walls_s"])


def compare(cells):
    return {str(h):{m:sum(c[m][f"safe_{h}"] for c in cells) for m in MODES} for h in (110,180)}


def native_window(data,end):
    rows = data[(data[:,0]>=end-(WIDTH-1)*STEP)&(data[:,0]<=end)]
    return [dict(zip(DECISIONS,row.tolist(),strict=True)) for row in rows]


def validate_pair(name,job,native_key,paths,draws):
    path,data = paths[name],draws[name]
    native_path,native_data = paths[native_key],draws[native_key]
    verify_branch(job,path,data,native_path)
    first = job["end"]+min(job["offsets"])*STEP
    np.testing.assert_array_equal(data[data[:,0]<first],native_data[native_data[:,0]<first])
    np.testing.assert_array_equal(data[data[:,0]==first,:6],native_data[native_data[:,0]==first,:6])
    active = np.isin(native_data[:,0],[job["end"]+i*STEP for i in job["offsets"]])
    if job["suffix"] is None and ((job["mode"]=="hold" and not native_data[active,4].any())
                                  or (job["mode"]=="refresh" and job["proposal"] is None and native_data[active,4].all())):
        np.testing.assert_array_equal(path,native_path)
    if job["suffix"] is not None:
        parent = paths[job["seed"]+"_"+job["mode"]]
        until = job["end"]+STEP
        np.testing.assert_array_equal(path[path[:,0]<until],parent[parent[:,0]<until])


def verify(report,paths,draws):
    design = report["plan"]
    for seed in design["anchors"]:
        np.testing.assert_array_equal(paths[seed+"_native"],reference(seed))
    for name,j in report["jobs"].items():
        base = j["seed"]+"_native"
        validate_pair(name,j,base,paths,draws)
        for tick in (j["end"]-(WIDTH-1)*STEP,j["end"]+STEP):
            np.testing.assert_array_equal(draws[f"{name}__rng_{tick}"],draws[f"{base}__rng_{tick}"])
    for key,r in report["fresh"].items():
        base = key+"_native"
        if r["end"] != first_opening(r["case"],paths[base],draws[base]):
            raise ValueError(f"Opening event mismatch for {key}")
        for mode,job in r["jobs"].items():
            validate_pair(key+"_"+mode,job,base,paths,draws)
            for tick in (r["end"]-(WIDTH-1)*STEP,r["end"]+STEP):
                np.testing.assert_array_equal(draws[f"{key}_{mode}__rng_{tick}"],draws[f"{key}_hold__rng_{tick}"])


def plot(report,paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Polygon
    fig,(ax,mx,bx)=plt.subplots(1,3,figsize=(16,4.8),width_ratios=(1.2,1,1),layout="constrained")
    rows=report["windows"][DONOR]
    t=[r["tick"]*DT for r in rows]
    ax.plot(t,[r["chosen_intent"] for r in rows],"-o",color="#257579",label="Retained intention")
    ax.plot(t,[r["target"] for r in rows],"--",color="#3f536b",label="Current proposal mean")
    for ok,label,marker,color in ((True,"Passed after one refresh (180 s limit)","o","#16774c"),
                                  (False,"Timed out after one refresh","X","#aa4931")):
        pts=[(tt,r["native_candidate"]) for tt,r,s in zip(t,rows,report["single_pulses"],strict=True)
             if s["sampled"]["safe_180"]==ok]
        ax.scatter([p[0] for p in pts],[p[1] for p in pts],color=color,marker=marker,s=62,label=label,zorder=3)
    ax.axhline(0,color="#b0b7b7",lw=.7)
    ax.set(title="Seven native decisions in 140103",xlabel="Time (s)",ylabel="Intention (internal units)")
    ax.legend(fontsize=8)
    walls=report["plan"]["cases"][DONOR]["spec"]["objects"][:2]
    for wall in walls:
        xy=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*wall["half_size"]
        yaw=wall.get("yaw",0.)
        c,s=np.cos(yaw),np.sin(yaw)
        vertices=xy@np.array([[c,s],[-s,c]])+wall["center"]
        mx.add_patch(Polygon(vertices,closed=True,color="#c4c4c0"))
    for mode,color,label in (("first","#ac5834","Refresh once"),("refresh","#5d6395","Refresh seven times"),
                             ("native","#16756d","Native hold")):
        path=paths[DONOR+"_"+mode]
        cleared=report["episodes"][DONOR+"_"+mode]["two_walls_s"]
        use=(path[:,0]>=rows[0]["tick"]-1)&(path[:,0]*DT<=(cleared or DEADLINE))
        mx.plot(path[use,1],path[use,2],color=color,lw=1.5,label=label)
    mx.set_aspect("equal",adjustable="datalim")
    mx.autoscale_view()
    mx.set(title="Path between walls in 140103",xlabel="Robot x (m)",ylabel="Robot y (m)")
    mx.legend(fontsize=8,loc="upper left")
    keys=list(report["fresh"])
    cells=[report["fresh"][k]["outcomes"] for k in keys]
    colors=ListedColormap(["#efe9e2","#95c7b2","#176d71"])
    arr=np.array([[int(c[m]["safe_110"])+int(c[m]["safe_180"]) for m in MODES] for c in cells])
    bx.imshow(arr,vmin=0,vmax=2,aspect="auto",cmap=colors)
    for (i,j),v in np.ndenumerate(arr):
        result=cells[i][MODES[j]]
        label=f"{result['time_s']:.1f} s" if v else "Timeout"
        if j and report["fresh"][keys[i]]["end"] is None:
            label="No trigger"
        bx.text(j,i,label,ha="center",va="center",color="white" if v==2 else "#342f2b",fontsize=8)
    bx.set(title="Four-wall passage in new seeds",xticks=range(3),xticklabels=("Native","Hold","Refresh"),
           yticks=range(len(keys)),yticklabels=[k.replace("_"," / ") for k in keys])
    fig.savefig(EVIDENCE/"renewal_window_01.png",dpi=155)
    plt.close(fig)


def report():
    design=plan()
    jobs={**design["jobs"],**pulse_jobs(design),**matched_jobs(design)}
    rows={**read(RUN/"episodes.json"),**read(RUN/"pulses.json"),**read(RUN/"matched.json")}
    assert rows.keys()==jobs.keys()
    fresh=read(RUN/"fresh.json")
    results=dict(plan=design,jobs=jobs,episodes=rows,fresh=fresh,gradient_updates=0,interval_s=STEP*DT,
                 primary_deadline_s=110.,extended_deadline_s=DEADLINE,decision_columns=DECISIONS,
                 path_columns=["tick_20ms","post_step_x_m","post_step_y_m","post_step_yaw_rad","forward_mps",
                               "turn_radps","measured_forward_mps","measured_turn_radps"],
                 design="Both native draws run on every decision. Hold forces the gate closed; refresh opens it and uses "
                        "the original Gaussian candidate. Target removes proposal noise; reflected negates the native "
                        "candidate without changing its magnitude. The alternative-proposal runs replace only seven "
                        "Gaussian innovations. Suffix runs reset only the intention RNG after the seven decisions. "
                        "Actor observations, contractions of the retained intent and the physical plant remain native. "
                        "Windows end at the archived alignment or its matched pose in the previously seen runs. New "
                        "seeds use the first native opening alignment on each map and mirror; the preceding seven "
                        "decisions are a retrospective intervention, not an online policy.")
    paths,draws,windows={},{},{}
    def add(name,folder,row):
        paths[name]=trajectory(row)
        with np.load(folder/"renewal.npz") as data:
            draws[name]=data["decisions"]
            for key in data.files:
                if key!="decisions":
                    draws[name+"__rng_"+key]=data[key]
    for name,row in rows.items():
        add(name,RUN/"episodes"/name,row)
    for seed,end in design["anchors"].items():
        windows[seed]=native_window(draws[seed+"_native"],end)
    for key,r in fresh.items():
        for mode,row in r["episodes"].items():
            add(key+"_"+mode,RUN/"fresh"/key/mode,row)
        r["outcomes"]={m:outcome(r["episodes"].get(m,r["episodes"]["native"])) for m in MODES}
        if r["end"] is not None:
            windows[key]=native_window(draws[key+"_native"],r["end"])
    results["windows"]=windows
    results["cases"]={k:{m:outcome(rows[k+"_"+m]) for m in (*MODES,"first")} for k in design["anchors"]}
    results["single_pulses"]=[]
    for off in range(1-WIDTH,1):
        name=DONOR+("_first" if off==1-WIDTH else f"_single_{abs(off)}")
        results["single_pulses"].append(dict(tick=design["anchors"][DONOR]+off*STEP,
            sampled=outcome(rows[name]),reflected=outcome(rows[f"{DONOR}_mirror_{abs(off)}"])))
    results["suffix_pairs"]={k:{str(s):{m:outcome(rows[f"{k}_{m}_suffix_{s}"]) for m in ("hold","refresh")}
                                for s in STREAMS} for k in (DONOR,design["second"],MATCHED_GATE)}
    results["proposal_checks"]={k:{str(s):outcome(rows[f"{k}_proposal_{s}"]) for s in STREAMS}
                                for k in (DONOR,design["second"])}
    first_refresh={}
    for k in (DONOR,design["second"],MATCHED_GATE):
        names=[k+"_native",*(f"{k}_{m}_suffix_{s}" for s in STREAMS for m in ("hold","refresh"))]
        for name in names:
            a=draws[name]
            events=a[(a[:,0]>design["anchors"][k])&(a[:,6]==1)]
            first_refresh[name]=dict(zip(DECISIONS,events[0].tolist(),strict=True)) if len(events) else None
    results["first_refresh_after_window"]=first_refresh
    results["matched_timeout_summary"]=compare([c for k,c in results["cases"].items() if k not in (DONOR,design["second"])])
    results["new_seed_summary"]={g:compare([r["outcomes"] for r in fresh.values() if r["case"]["layout"]==g]) for g in ("A","B")}
    contrasts={}
    for key,window in windows.items():
        pair=results["cases"][key] if key in design["anchors"] else fresh[key]["outcomes"]
        first=window[0]
        record=dict(pre_intent=first["previous_intent"],target=first["target"],refresh_p=first["refresh_probability"],
                    opposed=bool(first["previous_intent"]*first["target"]<0))
        for horizon in (110,180):
            flags=tuple(pair[m][f"safe_{horizon}"] for m in ("hold","refresh"))
            record[str(horizon)]={(True,False):"hold",(False,True):"refresh",(True,True):"both",(False,False):"neither"}[flags]
        contrasts[key]=record
    results["first_decision_contrasts"]=contrasts
    all_rows=[*rows.values(),*(row for r in fresh.values() for row in r["episodes"].values())]
    results.update(physical_episodes=len(all_rows),seen_episodes=len(rows),fresh_episodes=len(all_rows)-len(rows),
                   contact_episodes=sum(bool(r["contact"]) for r in all_rows),boundary_episodes=sum(r["boundary"] for r in all_rows),
                   tilt_episodes=sum(r["tilt"] for r in all_rows),checkpoint=WEIGHT.as_posix(),
                   paths=PATHS.as_posix(),draws=DRAWS.as_posix())
    verify(results,paths,draws)
    np.savez_compressed(PATHS,**paths)
    np.savez_compressed(DRAWS,**draws)
    plot(results,paths)
    save_json(REPORT,results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-archive",action="store_true")
    args=parser.parse_args()
    if args.verify_archive:
        with np.load(PATHS) as paths,np.load(DRAWS) as draws:
            verify(read(REPORT),paths,draws)
        print("Verified native trajectories, recipient prefixes, gate choices and renewal RNG states.")
    else:
        report()
