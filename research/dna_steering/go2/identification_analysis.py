"""Saved-data mechanics, phase overlap and bounded replacement plans for frozen S/P."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .identification import SLICES, LEGS, MODES, save

RADIUS=float(np.hypot(.1934,.0465+.0955))
METRICS=["ax","ay","yaw_accel","com_ax","com_ay","dvx","dvy","domega","dyaw","dheight","droll","dpitch",
         "Fx","Fy","Mz"]+[f"{leg}_{key}" for key in ("Fx","Fy","Fz","Mz","target_x","actual_x") for leg in LEGS]


def effect(delta,t):
    s=SLICES;h=max(t,1e-12)
    base=delta[s["base_v"]];com=delta[s["com_v"]];omega=delta[s["omega"]];angles=delta[s["rpy"]]
    result=[base[0]/h,base[1]/h,omega[2]/h,com[0]/h,com[1]/h,base[0],base[1],omega[2],angles[2],
            delta[s["height"]][0],angles[0],angles[1],delta[s["ground_force"]][0],delta[s["ground_force"]][1],delta[s["ground_moment"]][2]]
    f=delta[s["foot_force"]].reshape(4,3);m=delta[s["foot_moment"]].reshape(4,3)
    target=delta[s["foot_target"]].reshape(4,3);actual=delta[s["foot_world"]].reshape(4,3)
    result+=list(f[:,0])+list(f[:,1])+list(f[:,2])+list(m[:,2])+list(target[:,0])+list(actual[:,0])
    if t==0:result[:5]=[0.]*5
    return np.asarray(result)


def task_vector(delta):
    return np.r_[delta[SLICES["base_v"]][:2],RADIUS*delta[SLICES["omega"]][2]]


def phase_label(u):
    if u<.15:return "early_stance"
    if u<.50:return "mid_stance"
    if u<.65:return "late_stance"
    if u<.70:return "liftoff"
    if u<.85:return "swing"
    if u<.95:return "late_swing"
    return "touchdown"


def task_cost(frame,profile):
    return ((frame[SLICES["base_v"]][0]-profile["speed"])/.08)**2+((frame[SLICES["rpy"]][2]-profile["angle"])/.2)**2


def parse(path):
    left,context=path.stem.split("_p",1);method,seed=left.rsplit("_",1)
    return method,int(seed),int(context.split("_",1)[0]),"adapted" if "_adapted_" in path.stem else "matched"


def analyze(out):
    dest=out/"analysis";dest.mkdir(exist_ok=True)
    rows=[];overlaps=[];ranks=[];usage=[];scales=[];groups=[];plans=[];failures=[];steps=[];temporal=[]
    for path in sorted((out/"raw").glob("*.npz")):
        z=np.load(path);meta=json.loads(path.with_suffix(".json").read_text())
        method,seed,profile_id,origin=parse(path);condition=meta["condition"]
        frames=z["frames"];times=z["times"];eps=float(z["epsilon"]);pulse=float(z["pulse"])
        grouped=meta["grouped"];names=z["names"].tolist()
        primary=not grouped and pulse==.02 and eps==.02
        for a,anchor in enumerate(z["anchor_times"]):
            for mi,mode in enumerate(MODES):
                fs=frames[a,mi];base=fs[0];initial=base[0]
                info=dict(file=path.name,method=method,seed=seed,profile=profile_id,origin=origin,
                          condition=condition,anchor=float(round(anchor,6)),mode=mode,epsilon=eps,pulse=pulse)
                if not grouped and eps==.02:
                    for leg in range(4):
                        vectors=[]
                        for j in (2*leg,2*leg+1):
                            difference=fs[1+2*j]-fs[2+2*j]
                            width=float(difference[0,SLICES["raw"]][j]) if pulse==.02 else 2*eps
                            v=np.c_[difference[:,SLICES["base_v"]][:,:2],RADIUS*difference[:,SLICES["omega"]][:,2]]/width
                            vectors.append((v*np.sqrt(np.diff(times,prepend=0))[:,None]).ravel())
                        singular=np.linalg.svd(np.asarray(vectors).T,compute_uv=False)
                        temporal.append(dict(**info,leg=LEGS[leg],phase=float(initial[SLICES["phase"]][leg]),
                            ratio=float(singular[1]/singular[0]) if singular[0]>1e-8 else np.nan))
                height=fs[...,SLICES["height"]].min(1)[:,0]
                tilt=np.abs(fs[...,SLICES["rpy"]][...,:2]).max((1,2))
                for b in np.flatnonzero((height<.17)|(tilt>.9)):
                    failures.append(dict(**info,branch=int(b),height_min=float(height[b]),tilt_max=float(tilt[b])))
                chosen=[.002,.01,.04,.12,.24] if pulse==.02 else [.01,.12,.24,.40,.60]
                for h in chosen:
                    ti=int(np.argmin(abs(times-h)));actual_t=float(round(times[ti],6));columns=[]
                    for j,name in enumerate(names):
                        plus,minus=fs[1+2*j],fs[2+2*j]
                        width=float(plus[0,SLICES["raw"]][j]-minus[0,SLICES["raw"]][j]) if not grouped else 2*eps
                        denominator=width if pulse==.02 and not grouped else 2*eps
                        delta=(plus[ti]-minus[ti])/denominator
                        vector=task_vector(delta);columns.append(vector)
                        if not primary:continue
                        leg=j//2;u=float(initial[SLICES["phase"]][leg]);normal=float(initial[SLICES["normal"]][leg])
                        activity=float(initial[SLICES["raw"]][j]);asymmetric=abs(width-2*eps)>1e-9
                        row=dict(**info,horizon=actual_t,primitive=name,leg=LEGS[leg],role="SP"[j%2],
                            phase=u,phase_bin=int(u*12),phase_label=phase_label(u),normal=normal,loaded=normal>5.,
                            stance=u<.7,activity=activity,width=width,boundary=asymmetric,
                            target_speed=meta["profile"]["speed"],target_heading=meta["profile"]["angle"],
                            initial_vx=float(initial[SLICES["base_v"]][0]),initial_yaw=float(initial[SLICES["rpy"]][2]),
                            initial_roll=float(initial[SLICES["rpy"]][0]),initial_pitch=float(initial[SLICES["rpy"]][1]),
                            plus_cost_change=task_cost(plus[ti],meta["profile"])-task_cost(base[ti],meta["profile"]),
                            minus_cost_change=task_cost(minus[ti],meta["profile"])-task_cost(base[ti],meta["profile"]),
                            joint_response=float(np.linalg.norm(delta[SLICES["q"]])),
                            foot_response=float(np.linalg.norm(delta[SLICES["foot_world"]])),
                            contact_switch=bool(np.any((plus[ti,SLICES["normal"]]>5)!=(minus[ti,SLICES["normal"]]>5))))
                        row.update(zip(METRICS,effect(delta,actual_t)));rows.append(row)
                        if h==.12:
                            usage.append(dict(**info,primitive=name,phase=u,loaded=normal>5.,activity=activity,
                                authority=float(np.linalg.norm(vector)),available_increase=min(eps,1-activity),
                                available_decrease=min(eps,activity),plus_cost_change=row["plus_cost_change"],
                                minus_cost_change=row["minus_cost_change"]))
                    matrix=np.asarray(columns).T
                    if primary:
                        singular=np.linalg.svd(matrix,compute_uv=False)
                        ranks.append(dict(**info,horizon=actual_t,sigma1=singular[0],sigma2=singular[1],sigma3=singular[2],
                            rank05=int((singular>max(singular[0]*.05,1e-6)).sum())))
                        for leg in range(4):
                            x,y=matrix[:,2*leg],matrix[:,2*leg+1];nx,ny=np.linalg.norm(x),np.linalg.norm(y)
                            cosine=float(x@y/(nx*ny)) if min(nx,ny)>1e-5 else np.nan
                            overlaps.append(dict(**info,horizon=actual_t,leg=LEGS[leg],phase=float(initial[SLICES["phase"]][leg]),
                                loaded=bool(initial[SLICES["normal"]][leg]>5),S_norm=nx,P_norm=ny,
                                cosine=cosine,projection_residual=float(np.sqrt(max(0.,1-cosine*cosine))) if np.isfinite(cosine) else np.nan))
                    if primary and condition=="FL_slip" and origin=="matched" and mode=="tape" and h==.12 and a in (0,3,6,9):
                        nominal=out/"raw"/path.name.replace("matched_FL_slip","matched_nominal")
                        with np.load(nominal) as n:
                            reference=n["frames"][a,mi];reference_raw=reference[0,0,SLICES["raw"]]
                            for target_j in (0,1):
                                for sign in (1,-1):
                                    target_index=1+2*target_j+(0 if sign==1 else 1)
                                    target=task_vector(reference[target_index,ti]-reference[0,ti])
                                    raw=initial[SLICES["raw"]]
                                    lower=np.maximum(-.02,-raw[2:]);upper=np.minimum(.02,1-raw[2:])
                                    solution=lsq_linear(matrix[:,2:],target,bounds=(lower,upper),tol=1e-10)
                                    delta=np.r_[0.,0.,solution.x]
                                    plans.append(dict(method=method,seed=seed,profile=profile_id,anchor=float(anchor),
                                        target_j=target_j,sign=sign,delta=delta.tolist(),target=target.tolist(),
                                        initial_raw=raw.tolist(),target_norm=float(np.linalg.norm(target)),
                                        predicted_residual=float(np.linalg.norm(matrix@delta-target)),source_file=path.name))
                    if not primary:
                        for j,name in enumerate(names):
                            entry=dict(**info,horizon=actual_t,primitive=name,vector=matrix[:,j].tolist(),
                                input_direction=((fs[1+2*j,0,SLICES["raw"]]-fs[2+2*j,0,SLICES["raw"]])/(2*eps)).tolist())
                            if grouped:groups.append(entry)
                            elif pulse==.02:scales.append(entry)
                            else:
                                entry.update(zip(METRICS,effect((fs[1+2*j,ti]-fs[2+2*j,ti])/(2*eps),actual_t)))
                                entry.update(leg=LEGS[j//2],role="SP"[j%2],phase=float(initial[SLICES["phase"]][j//2]))
                                active=times<=pulse+1e-9
                                entry["mean_activity_width"]=float(np.trapezoid(
                                    fs[1+2*j,active,SLICES["raw"]][:,j]-fs[2+2*j,active,SLICES["raw"]][:,j],times[active])/pulse)
                                steps.append(entry)
    f=pd.DataFrame(rows);f.to_csv(dest/"effect_matrix.csv",index=False)
    pd.DataFrame(overlaps).to_csv(dest/"overlap.csv",index=False)
    pd.DataFrame(ranks).to_csv(dest/"rank.csv",index=False)
    pd.DataFrame(usage).to_csv(dest/"usage.csv",index=False)
    pd.DataFrame(steps).to_csv(dest/"step_effects.csv",index=False)
    pd.DataFrame(temporal).to_csv(dest/"temporal_overlap.csv",index=False)
    pd.DataFrame(failures,columns=["file","method","seed","profile","origin","condition","anchor","mode","epsilon","pulse",
                                  "branch","height_min","tilt_max"]).to_csv(dest/"failures.csv",index=False)
    save(dest/"scale_vectors.json",scales);save(dest/"group_vectors.json",groups);save(dest/"replacement_plans.json",plans)
    save(dest/"definitions.json",dict(task_vector="delta vx,delta vy,nominal support radius * delta omega_world_z",
        support_radius_m=RADIUS,primary_normalization="per initial actual S/P difference; 20ms pulse, asymmetric bounded secant flagged",
        step_normalization="per 2epsilon readout-bias knob; not constant actual activity exposure",
        acceleration="velocity difference between paired branches / elapsed time; not a hidden actuator torque or command derivative",
        contact_moment="about whole robot COM, not equal to torso acceleration times a fixed inertia",
        sensitivity_cutoff="task-vector norm >1e-5 m/s per activity for S/P cosine; otherwise unresolved",
        rank_threshold="relative singular value >.05 and absolute >1e-6; descriptive, metric dependent",
        task_cost="existing scale .08m/s/.20rad, speed and heading squared errors; diagnostic only, no training"))
    summarize(out)


def summarize(out):
    dest=out/"analysis";f=pd.read_csv(dest/"effect_matrix.csv");o=pd.read_csv(dest/"overlap.csv")
    keys=["origin","condition","method","mode","horizon","leg","role","phase_label","loaded"]
    numeric=["ax","ay","yaw_accel","com_ax","com_ay","Fx","Fy","Mz","dvx","domega","activity","boundary"]
    f.groupby(keys)[numeric].agg(["mean","median","count"]).to_csv(dest/"phase_summary.csv")
    n=f[(f.origin=="matched")&(f.condition=="nominal")&(f.method=="functional_memory")&(f["mode"]=="tape")]
    matrix=n[n.horizon==.12].groupby("primitive")[["ax","ay","yaw_accel","Fx","Fy","Mz"]].mean().reindex([f"{l}_{r}" for l in LEGS for r in "SP"])
    matrix.to_csv(dest/"mean_motion_matrix.csv")
    display=matrix.T.to_numpy();display=display/np.maximum(np.abs(display).max(1,keepdims=True),1e-12)
    fig,ax=plt.subplots(figsize=(10,4.5));image=ax.imshow(display,aspect="auto",cmap="coolwarm",vmin=-1,vmax=1)
    ax.set_xticks(range(8),matrix.index,rotation=20);ax.set_yticks(range(6),matrix.columns)
    ax.set_title("Nominal matched state: 20ms pulse, response at120ms; raw units/activity")
    for i in range(6):
        for j in range(8):ax.text(j,i,f"{matrix.iloc[j,i]:.2f}",ha="center",va="center",fontsize=8)
    fig.colorbar(image,ax=ax,label="Within-row signed gain / max absolute gain; annotations in raw units")
    fig.tight_layout();fig.savefig(dest/"motion_matrix.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(14,7),sharex=True)
    for k,h in enumerate((.01,.12,.24)):
        for role in "SP":
            p=n[(n.horizon==h)&(n.role==role)&(n.leg=="FL")].groupby("phase_bin")[["ax","yaw_accel"]].mean()
            ax[0,k].plot((p.index+.5)/12,p.ax,marker="o",label=role)
            ax[1,k].plot((p.index+.5)/12,p.yaw_accel,marker="o",label=role)
        for a in ax[:,k]:a.axvline(.7,color="gray",ls="--");a.axhline(0,color="gray",lw=.6);a.set(xlabel="Leg phase u",title=f"Response {h*1000:.0f}ms")
    ax[0,0].set_ylabel("FL forward accel gain (m/s2/activity)");ax[1,0].set_ylabel("FL yaw accel gain (rad/s2/activity)")
    ax[0,0].legend();fig.tight_layout();fig.savefig(dest/"phase_effects.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.2))
    part=o[(o.condition=="nominal")&(o.origin=="matched")&(o.method=="functional_memory")]
    for mode in MODES:
        p=part[part["mode"]==mode].groupby("horizon").cosine
        ax[0].plot(p.mean().index,p.apply(lambda x:x.abs().median()),marker="o",label=mode)
        ax[1].plot(p.mean().index,p.apply(lambda x:(x.dropna().abs()>.95).mean()),marker="o",label=mode)
    ax[0].set(xlabel="Response time(s)",ylabel="Median absolute S/P cosine",ylim=(0,1.03))
    ax[1].set(xlabel="Response time(s)",ylabel="Fraction |cosine|>.95");ax[0].legend()
    fig.tight_layout();fig.savefig(dest/"overlap.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.2))
    for role in "SP":
        p=n[(n.role==role)&(n.horizon==.12)].groupby("phase_bin")
        ax[0].plot((p.activity.mean().index+.5)/12,p.activity.mean(),marker="o",label=role)
        authority=p.apply(lambda g:np.sqrt(g.dvx**2+g.dvy**2+(RADIUS*g.domega)**2).mean(),include_groups=False)
        ax[1].plot((authority.index+.5)/12,authority,marker="o",label=role)
    ax[0].set(xlabel="Phase u",ylabel="Existing neural activity");ax[1].set(xlabel="Phase u",ylabel="Local task velocity authority/unit activity")
    ax[0].legend();fig.tight_layout();fig.savefig(dest/"activity_vs_authority.png",dpi=170);plt.close(fig)
    fixed=np.load(out/"raw/functional_memory_801_p0_matched_nominal.npz");frames=fixed["frames"][0,0];t=fixed["times"]
    fig,ax=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for j,role in ((0,"S"),(1,"P")):
        width=frames[1+2*j,0,SLICES["raw"]][j]-frames[2+2*j,0,SLICES["raw"]][j]
        delta=(frames[1+2*j]-frames[2+2*j])/width
        ax[0,0].plot(t,delta[:,SLICES["base_v"]][:,0],label=role)
        ax[0,1].plot(t,delta[:,SLICES["omega"]][:,2],label=role)
        ax[1,0].plot(t,delta[:,SLICES["foot_force"]][:,0],label=role)
        ax[1,1].plot(t,delta[:,SLICES["filtered"]][:,j],label=role)
    for a,label in zip(ax.flat,("Forward velocity response (m/s/activity)","Yaw-rate response (rad/s/activity)",
                               "FL ground Fx response (N/activity)","Filtered activity response / activity")):
        a.set(ylabel=label,xlabel="Time since pulse (s)");a.axvline(.02,color="gray",ls="--");a.axhline(0,color="gray",lw=.6)
    ax[0,0].legend();fig.tight_layout();fig.savefig(dest/"fixed_state_impulse.png",dpi=170);plt.close(fig)
    report_tables(out)
    plot_actuation(out)
    if (out/"replacement/metrics.csv").exists():replacement_report(out)


def plot_actuation(out):
    """Reconstruct body-relative actual foot geometry from saved actual joint angles."""
    import mujoco
    from .control import Go2Plant
    z=np.load(out/"raw/functional_memory_801_p0_matched_nominal.npz");f=z["frames"][0,0];times=z["times"]
    plant=Go2Plant();plant.reset();foot=np.empty((5,len(times)))
    for b in range(5):
        for i,frame in enumerate(f[b]):
            plant.data.qpos[plant.qadr]=frame[SLICES["q"]].reshape(4,3)
            mujoco.mj_forward(plant.model,plant.data);foot[b,i]=plant.feet()[0,0]
    fig,ax=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for j,role in ((0,"S"),(1,"P")):
        plus,minus=f[1+2*j],f[2+2*j];width=plus[0,SLICES["raw"]][j]-minus[0,SLICES["raw"]][j]
        d=(plus-minus)/width
        ax[0,0].plot(times,d[:,SLICES["foot_target"]][:,0],label=role+" target")
        ax[0,0].plot(times,(foot[1+2*j]-foot[2+2*j])/width,ls="--",label=role+" actual")
        ax[0,1].plot(times,np.linalg.norm(d[:,SLICES["q"]][:,:3],axis=1),label=role)
        ax[1,0].plot(times,np.linalg.norm(d[:,SLICES["target_torque"]][:,:3],axis=1),label=role+" command")
        ax[1,0].plot(times,np.linalg.norm(d[:,SLICES["torque"]][:,:3],axis=1),ls="--",label=role+" actual")
        ax[1,1].plot(times,d[:,SLICES["foot_moment"]][:,2],label=role)
    for a,label in zip(ax.flat,("FL foot x in body frame (m/activity)","Actual FL joint response L2 (rad/activity)",
                               "FL torque response L2 (Nm/activity)","FL ground moment about COM z (Nm/activity)")):
        a.set(xlabel="Time(s)",ylabel=label);a.axvline(.02,color="gray",ls="--");a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/"analysis/actuation_chain.png",dpi=170);plt.close(fig)


def replacement_report(out):
    dest=out/"analysis";r=pd.read_csv(out/"replacement/metrics.csv");valid=r[r.resolved].copy()
    valid["improved"]=valid.replacement_relative_error<valid.weak_relative_error
    valid.groupby("mode")[["weak_relative_error","replacement_relative_error","predicted_relative_error","improved"]].agg(["mean","median","count"]).to_csv(dest/"replacement_summary.csv")
    valid[(valid.replacement_relative_error>.5)|~valid.improved].to_csv(out/"replacement/failure_cases.csv",index=False)
    fig,ax=plt.subplots(1,2,figsize=(11,4.4))
    for a,(mode,g) in zip(ax,valid.groupby("mode")):
        a.scatter(g.weak_relative_error,g.replacement_relative_error,s=14,alpha=.6)
        a.plot([0,2.3],[0,2.3],"k--",lw=.7);a.set(xlabel="Weak-FL uncorrected relative error",ylabel="Other-leg replacement error",title=mode,xlim=(0,2.3),ylim=(0,2.3))
    fig.tight_layout();fig.savefig(dest/"replacement_validation.png",dpi=170);plt.close(fig)
    f=pd.read_csv(dest/"effect_matrix.csv")
    f=f[(f.method=="functional_memory")&(f.origin=="matched")&(f.condition=="FL_slip")&(f["mode"]=="tape")&(f.horizon==.12)]
    constraints=[]
    for plan in json.loads((dest/"replacement_plans.json").read_text()):
        g=f[(f.seed==plan["seed"])&(f.profile==plan["profile"])&(abs(f.anchor-plan["anchor"])<1e-8)]
        g=g.set_index("primitive").reindex([f"{leg}_{role}" for leg in LEGS for role in "SP"])
        matrix=np.stack([g.dvx,g.dvy,RADIUS*g.domega])[:,2:];target=np.asarray(plan["target"])
        value=np.linalg.lstsq(matrix,target,rcond=None)[0];norm=max(np.linalg.norm(target),1e-12)
        constraints.append({k:plan[k] for k in ("seed","profile","anchor","target_j","sign")}|dict(
            unbounded_residual=float(np.linalg.norm(matrix@value-target)/norm),
            unbounded_max_activity=float(np.abs(value).max()),bounded_residual=plan["predicted_residual"]/norm))
    pd.DataFrame(constraints).to_csv(dest/"replacement_constraints.csv",index=False)


def report_tables(out):
    dest=out/"analysis";f=pd.read_csv(dest/"effect_matrix.csv");o=pd.read_csv(dest/"overlap.csv");rank=pd.read_csv(dest/"rank.csv")
    nominal=(f.origin=="matched")&(f.condition=="nominal")&(f.method=="functional_memory")&(f["mode"]=="tape")
    phase=f[nominal&(f.horizon==.12)&(f.leg=="FL")].groupby(["phase_label","role"])[["ax","ay","yaw_accel","Fx","Mz","activity","boundary"]].mean()
    phase.to_csv(dest/"key_phase_values.csv")
    rows=[]
    for key,g in o.groupby(["origin","condition","method","mode","horizon"]):
        valid=g.cosine.dropna()
        rows.append(dict(**dict(zip(["origin","condition","method","mode","horizon"],key)),total_pairs=len(g),resolved_pairs=len(valid),
            median_abs_cosine=float(valid.abs().median()),parallel_fraction=float((valid>.95).mean()),
            antiparallel_fraction=float((valid<-.95).mean()),overlap95=float((valid.abs()>.95).mean()),
            median_residual=float(g.projection_residual.median())))
    pd.DataFrame(rows).to_csv(dest/"overlap_summary.csv",index=False)
    rank.groupby(["origin","condition","method","mode","horizon"])[["sigma1","sigma2","sigma3","rank05"]].median().to_csv(dest/"rank_summary.csv")
    validations=[];lookup={}
    key_columns=["method","seed","profile","condition","origin","mode","anchor","horizon"]
    for key,g in f.groupby(key_columns):
        q=g.set_index("primitive").reindex([f"{l}_{r}" for l in LEGS for r in "SP"])
        lookup[key]=(np.stack([q.dvx,q.dvy,RADIUS*q.domega]),list(q.index))
    for kind,file in (("scale","scale_vectors.json"),("group","group_vectors.json")):
        for row in json.loads((dest/file).read_text()):
            key=tuple(row[k] for k in key_columns)
            if key not in lookup:continue
            matrix,names=lookup[key]
            actual=np.asarray(row["vector"])
            predicted=matrix@np.asarray(row["input_direction"]) if kind=="group" else matrix[:,names.index(row["primitive"])]
            norm=max(np.linalg.norm(actual),np.linalg.norm(predicted),1e-6)
            validations.append({k:v for k,v in row.items() if k not in ("vector","input_direction")}|dict(kind=kind,
                vx_actual=float(actual[0]),yaw_actual=float(actual[2]/RADIUS),vx_predicted=float(predicted[0]),
                yaw_predicted=float(predicted[2]/RADIUS),relative_error=float(np.linalg.norm(actual-predicted)/norm),
                norm_actual=float(np.linalg.norm(actual)),norm_predicted=float(np.linalg.norm(predicted))))
    pd.DataFrame(validations).to_csv(dest/"local_linearity.csv",index=False)
    validation=pd.DataFrame(validations)
    validation[validation.relative_error>.2].to_csv(dest/"local_linearity_failures.csv",index=False)
    group=validation[(validation.kind=="group")&(validation["mode"]=="tape")&(validation.horizon==.12)]
    group=group.groupby("primitive")[["vx_actual","yaw_actual"]].mean()
    headings=[]
    for file in sorted({r["file"] for r in json.loads((dest/"group_vectors.json").read_text())}):
        z=np.load(out/"raw"/file);a=z["frames"];epsilon=float(z["epsilon"])
        for h in (.12,.24):
            ti=int(np.argmin(abs(z["times"]-h)))
            for anchor in range(len(a)):
                for mi,mode in enumerate(MODES):
                    for j,name in enumerate(z["names"].tolist()):
                        delta=(a[anchor,mi,1+2*j,ti]-a[anchor,mi,2+2*j,ti])/(2*epsilon)
                        headings.append(dict(file=file,anchor=float(z["anchor_times"][anchor]),mode=mode,
                            horizon=h,primitive=name,yaw_angle_gain=float(delta[SLICES["rpy"]][2])))
    pd.DataFrame(headings).to_csv(dest/"group_actual_heading.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,6))
    for name,row in group.iterrows():
        vx,turn=row.vx_actual,RADIUS*row.yaw_actual
        color="tab:blue" if name.endswith("_S") else ("tab:orange" if name.endswith("_P") else "tab:green")
        ax.annotate("",xy=(vx,turn),xytext=(0,0),arrowprops=dict(arrowstyle="->",color=color,lw=1.7))
        ax.annotate(name,(vx,turn),xytext=(4,4),textcoords="offset points",fontsize=8)
    ax.axhline(0,color="gray",lw=.6);ax.axvline(0,color="gray",lw=.6)
    ax.set(xlabel="Forward velocity gain (m/s/bias unit)",ylabel="Support radius x yaw rate gain (m/s/bias unit)",
        title="Actual matched multi-leg pulses, response at120ms",xlim=(-.010,.033),ylim=(-.018,.035))
    fig.tight_layout();fig.savefig(dest/"cross_leg_directions.png",dpi=170);plt.close(fig)
    state_rows=[]
    x=f[(f.method=="functional_memory")&(f.horizon==.12)]
    index=["seed","profile","anchor","mode","primitive"]
    nominal=x[(x.origin=="matched")&(x.condition=="nominal")].set_index(index)
    for condition in ("slow","friction","FL_slip"):
        changed=x[(x.origin=="matched")&(x.condition==condition)].set_index(index)
        for key,g in changed.iterrows():
            original=nominal.loc[key]
            v=np.array([g.dvx,g.dvy,RADIUS*g.domega]);v0=np.array([original.dvx,original.dvy,RADIUS*original.domega])
            norm=np.linalg.norm(v);norm0=np.linalg.norm(v0)
            state_rows.append(dict(**dict(zip(index,key)),condition=condition,leg=g.leg,role=g.role,
                loaded=g.loaded,phase=g.phase,nominal_norm=norm0,changed_norm=norm,
                gain_ratio=norm/norm0 if norm0>1e-5 else np.nan,
                cosine=float(v@v0/(norm*norm0)) if min(norm,norm0)>1e-5 else np.nan,
                probed_foot_Fx=g[g.leg+"_Fx"],nominal_foot_Fx=original[g.leg+"_Fx"],
                probed_foot_Mz=g[g.leg+"_Mz"],nominal_foot_Mz=original[g.leg+"_Mz"]))
    env=pd.DataFrame(state_rows);env.to_csv(dest/"matched_environment.csv",index=False)
    env.groupby(["condition","mode","leg","role"])[["gain_ratio","cosine","changed_norm","nominal_norm"]].median().to_csv(dest/"environment_summary.csv")
    fig,ax=plt.subplots(1,2,figsize=(12,4.2))
    for role in "SP":
        q=env[(env["mode"]=="tape")&(env.leg=="FL")&(env.role==role)].groupby("condition").gain_ratio.median().reindex(["slow","friction","FL_slip"])
        ax[0].plot(range(3),q,marker="o",label=role)
        q=env[(env["mode"]=="tape")&(env.condition=="FL_slip")&(env.role==role)].groupby("leg").gain_ratio.median().reindex(LEGS)
        ax[1].plot(range(4),q,marker="o",label=role)
    ax[0].set_xticks(range(3),["motor tau.020","friction.4","FL friction.05"])
    ax[1].set_xticks(range(4),LEGS)
    for a in ax:a.axhline(1,color="gray",ls="--");a.set_ylabel("Median authority / same-state nominal at120ms")
    ax[0].set_title("FL response under parameter switches");ax[1].set_title("Other legs under weak FL contact");ax[0].legend()
    fig.tight_layout();fig.savefig(dest/"matched_environment.png",dpi=170);plt.close(fig)
    x[x.anchor>=5.].groupby(["origin","condition","method","mode","role"])[["activity","initial_vx","initial_yaw","initial_roll","initial_pitch","normal"]].mean().to_csv(dest/"native_state_usage.csv")
    feedback=[]
    for key,g in x.groupby(["origin","condition","seed","profile","anchor","primitive"]):
        if len(g)!=2:continue
        g=g.set_index("mode");a=g.loc["tape"];b=g.loc["feedback"]
        va=np.array([a.dvx,a.dvy,RADIUS*a.domega]);vb=np.array([b.dvx,b.dvy,RADIUS*b.domega])
        feedback.append(dict(origin=key[0],condition=key[1],primitive=key[-1],
            feedback_to_tape=float(np.linalg.norm(vb)/np.linalg.norm(va)) if np.linalg.norm(va)>1e-5 else np.nan))
    pd.DataFrame(feedback).to_csv(dest/"feedback_response.csv",index=False)
    coupling=[]
    for row in f.itertuples(index=False):
        force=np.array([[getattr(row,leg+"_"+axis) for axis in ("Fx","Fy","Fz")] for leg in LEGS])
        norms=np.linalg.norm(force,axis=1);total=norms.sum();j=LEGS.index(row.leg)
        coupling.append(dict(method=row.method,origin=row.origin,condition=row.condition,mode=row.mode,
            horizon=row.horizon,leg=row.leg,role=row.role,loaded=row.loaded,
            other_leg_share=float((total-norms[j])/total) if total>1e-5 else np.nan))
    pd.DataFrame(coupling).to_csv(dest/"cross_leg_coupling.csv",index=False)
    phase=n=f[(f.origin=="matched")&(f.condition=="nominal")&(f.method=="functional_memory")&(f["mode"]=="tape")&(f.horizon==.12)&(f.role=="S")]
    fig,ax=plt.subplots(1,2,figsize=(12,4.2))
    for leg,g in phase.groupby("leg"):
        p=g.groupby("phase_bin")[["normal","loaded"]].mean()
        ax[0].plot((p.index+.5)/12,p.normal,marker="o",label=leg)
        ax[1].plot((p.index+.5)/12,p.loaded,marker="o",label=leg)
    for a in ax:a.axvline(.7,color="gray",ls="--");a.set_xlabel("Planned leg phase u")
    ax[0].set_ylabel("Actual initial foot normal force (N)");ax[1].set_ylabel("Fraction loaded >5N");ax[0].legend()
    fig.tight_layout();fig.savefig(dest/"actual_contact_phase.png",dpi=170);plt.close(fig)
    step=pd.read_csv(dest/"step_effects.csv")
    fig,ax=plt.subplots(1,2,figsize=(12,4.2))
    part=step[(step.condition=="nominal")&(step["mode"]=="tape")&(step.leg=="FL")]
    for role,g in part.groupby("role"):
        p=g.groupby("horizon")[["dvx","domega"]].mean()
        ax[0].plot(p.index,p.dvx,marker="o",label=role);ax[1].plot(p.index,p.domega,marker="o",label=role)
    ax[0].set(xlabel="Time(s),bias removed at .4s",ylabel="FL forward velocity gain / bias unit")
    ax[1].set(xlabel="Time(s)",ylabel="FL yaw rate gain / bias unit");ax[0].legend()
    fig.tight_layout();fig.savefig(dest/"pulse_vs_step.png",dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("output",type=Path);args=parser.parse_args();analyze(args.output)


if __name__=="__main__":main()
