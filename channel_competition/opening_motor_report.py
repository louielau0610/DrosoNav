"""Archive matched motor exchanges, trajectory checks and controller-state controls."""
import argparse

import numpy as np

from channel_competition.opening_motor import (
    DT,EVIDENCE,FOCAL,INPUTS,PATHS,REPORT,RUN,WEIGHT,bout_jobs,commands,jobs,read,references,save_json,state_jobs)


def motion(path,opening,side):
    i=int(np.searchsorted(path[:,0],opening))
    summary={}
    for n in (15,50,100):
        p=path[i-1:i+n,1:4]
        u=path[i:i+n,4:]
        if len(u)!=n:
            continue
        yaw=np.unwrap(p[:,2])
        mid=(yaw[:-1]+yaw[1:])/2
        dx,dy=np.diff(p[:,:2],axis=0).T
        body=dx*np.cos(mid)+dy*np.sin(mid)
        summary[str(n)]=dict(command_negative_s=float(np.sum(u[:,0]<0)*DT),
            command_reverse_s=float(np.sum(u[:,0]<-.04)*DT),reverse_travel_m=float(-body.clip(max=0).sum()),
            along_m=float(dx.sum()),toward_opening_m=float(-side*dy.sum()),turn_to_opening_rad=float(-side*(yaw[-1]-yaw[0])))
    return summary


def outcome(r):
    return dict(safe=r["safe"],two_walls=r["two_walls_safe"] is not None,time_s=r["time_s"],
                contact=bool(r["contact"]),boundary=r["boundary"],tilt=r["tilt"])


def join_differences(pack,key,refkey):
    a,b=(k+"__" for k in (key,refkey))
    for field in ("ego","boxes","rng"):
        np.testing.assert_array_equal(pack[a+field],pack[b+field])
    num_fields=sum(f.startswith(a+"state_") for f in pack)
    diff=[float(np.max(np.abs(pack[a+f"state_{i}"]-pack[b+f"state_{i}"]))) for i in range(num_fields)]
    return dict(equal_observations_and_rng=True,state_max_abs_differences=diff)


def verify_paths(plan,refs,pack):
    checked=0
    with np.load(INPUTS) as native:
        for name,j in plan.items():
            if "reuse" in j:
                continue
            k=j["context"]
            c=refs[k]
            a=pack[name]
            t=c["opening"]
            end=t+j["ticks"]
            release=native[k+"_release"]
            hold=native[k+"_hold"]
            np.testing.assert_array_equal(a[a[:,0]<t],release[release[:,0]<t])
            donor=commands(native,refs,j)
            use=(a[:,0]>=t)&(a[:,0]<end)
            if donor is not None:
                np.testing.assert_array_equal(a[use,4:],donor[(a[use,0]-t).astype(int)])
            if j["mode"] in ("late","HH"):
                np.testing.assert_array_equal(a[a[:,0]<end],hold[hold[:,0]<end])
            if j["mode"]=="RR":
                np.testing.assert_array_equal(a,release)
            if j.get("state_part")=="both":
                np.testing.assert_array_equal(a,pack[k+"_50_late"])
            checked+=1
    return checked


def plot(refs,cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig,(ax,bx)=plt.subplots(1,2,figsize=(12.6,5.0),layout="constrained",width_ratios=(1.5,1))
    keys=[*FOCAL,*(k for k in refs if k not in FOCAL)]
    variants=("RR","HR","RH","HH","no_reverse","late")
    z=np.array([[cells[k]["50"][m]["safe"] for m in variants] for k in keys])
    def matrix(axis,values,xnames,ynames,title):
        axis.imshow(values,vmin=0,vmax=1,aspect="auto",cmap=ListedColormap(["#f0e8df","#207577"]))
        for (i,j),value in np.ndenumerate(values):
            axis.text(j,i,"Pass" if value else "Fail",ha="center",va="center",fontsize=8,
                      color="white" if value else "#684e48")
        axis.set(xticks=range(len(xnames)),xticklabels=xnames,yticks=range(len(ynames)),yticklabels=ynames,title=title)
        axis.tick_params(axis="x",labelsize=8)
    matrix(ax,z,("Release\nboth","Hold\nforward","Hold\nturn","Hold\nboth","Zero\nreverse","Delay\nrelease"),
           [k.replace("_"," / ") for k in keys],"One second of commands at the opening")
    state=("HH","population","intent","late")
    matrix(bx,np.array([[cells[k]["50"][m]["safe"] for m in state] for k in keys]),
           ("Early\nstate","Late\npopulations","Late\nintention","Late\nstate"),[""]*len(keys),
           "Identical physical history at handback")
    path=EVIDENCE/"opening_motor_01.png"
    fig.savefig(path,dpi=155)
    plt.close(fig)
    return path.as_posix()


def report():
    refs=references()
    plan={**jobs(refs),**state_jobs(refs),**bout_jobs(refs)}
    rows={**read(RUN/"episodes.json"),**read(RUN/"states.json"),**read(RUN/"bouts.json")}
    if set(rows)!={k for k,j in plan.items() if "reuse" not in j}:
        raise ValueError("Incomplete set of physical runs")
    pack={}
    cells={k:{} for k in refs}
    motions={}
    unequal={}
    with np.load(INPUTS) as native:
        for k,c in refs.items():
            for source in ("hold","release"):
                motions[k+"_"+source]=motion(native[k+"_"+source],c["opening"],c["side"])
        for name,j in plan.items():
            k=j["context"]
            c=refs[k]
            n=str(j["ticks"])
            cell=cells[k].setdefault(n,{"RR":outcome(c["release"])})
            r=c[j["reuse"]] if "reuse" in j else rows[name]
            cell[j.get("state_part",j["mode"])]=outcome(r)
            if "reuse" in j:
                continue
            with np.load(r["source"]) as a:
                path=np.column_stack((np.rint(a["time"]/DT),a["pose"],a["command"]))
            pack[name]=path
            motions[name]=motion(path,c["opening"],c["side"])
            join=RUN/"episodes"/name/"join.npz"
            if join.is_file():
                with np.load(join) as a:
                    for field in a.files:
                        pack[name+"__"+field]=a[field]
    for k,windows in cells.items():
        for n in windows:
            h=f"{k}_{n}_HH"
            d=f"{k}_{n}_late"
            if d+"__ego" in pack:
                unequal[f"{k}_{n}"]=join_differences(pack,h,d)
    comparisons={}
    for group in ("C","B"):
        group_keys=[k for k,c in refs.items() if c["layout"]==group]
        primary=[cells[k]["50"] for k in group_keys]
        comparisons[group]={m:dict(total=len(primary),safe=sum(v[m]["safe"] for v in primary),
            gained_vs_release=sum(v[m]["safe"] and not v["RR"]["safe"] for v in primary),
            lost_vs_release=sum(not v[m]["safe"] and v["RR"]["safe"] for v in primary))
            for m in ("RR","HR","RH","HH","no_reverse","late","population","intent")}
    count=verify_paths(plan,refs,pack)
    np.savez_compressed(PATHS,**pack)
    save_json(REPORT,dict(checkpoint=WEIGHT.as_posix(),gradient_updates=0,new_physical_episodes=count,
        reused_release_and_hold=len(refs)*2,reused_late_one_tick=sum(j.get("reuse")=="late_5" for j in plan.values()),
        comparisons=comparisons,conditions=plan,references=refs,episodes=rows,cells=cells,join_checks=unequal,motion=motions,
        figure=plot(refs,cells),references_npz=INPUTS.as_posix(),trajectories=PATHS.as_posix(),
        columns=["command_tick_20ms","post_step_x_m","post_step_y_m","post_step_yaw_rad","forward_mps","turn_radps"],
        design="Same frozen v37 as the release study. At the opening the rear limit returns to its real value, except in the delayed "
               "sensory control. In the fixed window both components are replayed: first letter forward, second turn; R from that "
               "case's release, H from its sustained input, X from the other focal released trajectory at its own opening. "
               "Only the post-window policy controls subsequent commands. The applied command is used for recurrent feedback. "
               "The delayed sensory control instead uses the original sustained sensor until the end of the window, then releases. "
               "RR shams check the entire released trajectory. HH and delayed runs match every physical tick up to handback. "
               "Population transplants replace states 0-2, intention replaces state 3, from the delayed run into HH immediately "
               "before the first free decision. no_reverse zeroes negative recorded forward values only, keeping the rest of RR fixed. "
               "A negative bout is a contiguous run of negative released forward commands. Reverse travel integrates negative signed "
               "planar displacements projected onto the body heading. All ten references are previously studied cases."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-archive",action="store_true")
    args=parser.parse_args()
    if args.verify_archive:
        j=read(REPORT)
        with np.load(PATHS) as pack:
            n=verify_paths(j["conditions"],j["references"],pack)
            for name in j["join_checks"]:
                if join_differences(pack,name+"_HH",name+"_late")!=j["join_checks"][name]:
                    raise ValueError(f"Controller state mismatch: {name}")
        print(f"Verified prefixes and applied commands in {n} archived episodes, including the combined population and intent transfers.")
    else:
        report()
