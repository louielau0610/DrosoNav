"""Frozen-controller S/P identification from exact paired MuJoCo states."""
import argparse
import copy
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import mujoco
import numpy as np
import pandas as pd
import torch
from .control import Settings, Go2Plant, LEGS, rpy
from .experiment import load_nn, METHODS, SEEDS
from .run import policy_activity

HERE = Path(__file__).parent
STUDY = HERE.parent/"results/go2_comparison_20261103_01"
CONDITIONS = ("nominal", "slow", "friction", "FL_slip")
MODES = ("tape", "feedback")
EPSILON = .02
FIELDS = [("base_v",3),("com_v",3),("omega",3),("rpy",3),("height",1),
          ("q",12),("dq",12),("torque",12),("target_torque",12),("qref",12),
          ("foot_target",12),("foot_world",12),("foot_force",12),("foot_moment",12),
          ("ground_force",3),("ground_moment",3),("raw",8),("filtered",8),
          ("phase",4),("stance",4),("normal",4),("other_ground",1)]
SLICES = {}; cursor = 0
for name, size in FIELDS:
    SLICES[name] = slice(cursor,cursor+size); cursor += size


def save(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8")


def settings(condition):
    return Settings(motor_tau=.02 if condition=="slow" else .008,
                    friction=.4 if condition=="friction" else .8)


def apply_environment(plant, condition):
    plant.c.motor_tau = .02 if condition=="slow" else .008
    friction = .4 if condition=="friction" else .8
    plant.c.friction = friction
    plant.model.geom_friction[plant.geoms,0] = friction
    if condition=="FL_slip": plant.model.geom_friction[plant.geoms[0],0] = .05


def demand(profile, t):
    return (profile["angle"] if t>=2.2 else 0., profile["speed"] if t>=1.6 else .16)


def profiles(seed):
    rng=np.random.default_rng(658101+seed)
    return [dict(id=j,speed=speed,angle=angle,phase0=float(rng.uniform(0.,1.)))
            for j,(speed,angle) in enumerate((s,a) for s in (.18,.30) for a in (0.,.6 if seed%2 else -.6))]


def snapshot(plant, policy, t, index):
    data=mujoco.MjData(plant.model);mujoco.mj_copyData(data,plant.model,plant.data)
    state=np.empty(mujoco.mj_stateSize(plant.model,mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(plant.model,plant.data,state,mujoco.mjtState.mjSTATE_INTEGRATION)
    return dict(data=data,torque=plant.torque.copy(),qref=plant.last_qref.copy(),
        filtered=plant.filtered_activity.copy(),phase0=plant.phase0,
        neural=policy.state.detach().clone(),t=t,index=index,integration=state)


def restore(plant, policy, anchor, condition):
    apply_environment(plant,condition)
    mujoco.mj_copyData(plant.data,plant.model,anchor["data"])
    plant.torque[:]=anchor["torque"];plant.last_qref=anchor["qref"].copy()
    plant.filtered_activity[:]=anchor["filtered"];plant.phase0=anchor["phase0"]
    policy.batch=1;policy.state=anchor["neural"].clone()


class Observer:
    """Forward on a scratch data copy: physical integration/warmstarts remain untouched."""
    def __init__(self, plant, anchor):
        self.plant=plant;self.data=mujoco.MjData(plant.model)
        yaw=rpy(anchor["data"].xmat[plant.base].reshape(3,3))[2]
        self.axes=np.array([[np.cos(yaw),-np.sin(yaw),0.],[np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])
        self.floor=mujoco.mj_name2id(plant.model,mujoco.mjtObj.mjOBJ_GEOM,"floor")

    def read(self, t, raw, target, feet):
        p=self.plant;m,d=p.model,self.data
        mujoco.mj_copyData(d,m,p.data);mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
        velocity=np.empty(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,p.base,velocity,0)
        forces=np.zeros((4,3));moments=np.zeros((4,3));normal=np.zeros(4)
        total_f=np.zeros(3);total_m=np.zeros(3);other=0;wrench=np.empty(6)
        for k,con in enumerate(d.contact):
            if con.efc_address<0 or self.floor not in (con.geom1,con.geom2): continue
            sign=1. if con.geom1==self.floor else -1.
            robot_geom=con.geom2 if sign==1. else con.geom1
            mujoco.mj_contactForce(m,d,k,wrench)
            frame=con.frame.reshape(3,3)
            force=sign*(frame.T@wrench[:3]);moment=np.cross(con.pos-d.subtree_com[p.base],force)+sign*(frame.T@wrench[3:])
            total_f+=force;total_m+=moment
            matched=np.flatnonzero(p.geoms==robot_geom)
            if len(matched):
                j=int(matched[0]);forces[j]+=force;moments[j]+=moment;normal[j]+=wrench[0]
            else: other+=1
        u,stance,_,_=p.gait(t)
        values=dict(base_v=self.axes.T@velocity[3:],com_v=self.axes.T@d.subtree_linvel[p.base],
            omega=self.axes.T@velocity[:3],rpy=rpy(d.xmat[p.base].reshape(3,3)),height=[d.qpos[2]],
            q=d.qpos[p.qadr],dq=d.qvel[p.vadr],torque=p.torque[p.act],target_torque=target[p.act],qref=p.last_qref,
            foot_target=feet,foot_world=d.site_xpos[p.sites],foot_force=forces@self.axes,foot_moment=moments@self.axes,
            ground_force=self.axes.T@total_f,ground_moment=self.axes.T@total_m,raw=raw,filtered=p.filtered_activity,
            phase=u,stance=stance,normal=normal,other_ground=[other])
        return np.concatenate([np.asarray(values[name]).ravel() for name,_ in FIELDS])


def source_run(kind, seed, profile, condition):
    plant=Go2Plant(settings(condition));plant.reset(profile["phase0"])
    policy=load_nn(STUDY,kind,seed,"es16");neutral=np.tile([1.,0.],(4,1))
    for _ in range(100):
        tau,_,_=plant.low_level(neutral,0.,standing=True)
        for _ in range(5):plant.step(tau)
    apply_environment(plant,condition)
    policy.reset(1);policy.state[:]=torch.as_tensor(neutral,dtype=policy.state.dtype)
    times=[round((start+(k+.5)/18.)/.02)*.02 for start in (3.,5.) for k in range(6)]
    indices={round(t/.01) for t in times};anchors=[];tape=[];qposes=[];frames=[]
    for i in range(640):
        t=i*.01
        if i in indices:anchors.append(snapshot(plant,policy,t,i))
        if i%2==0:raw=policy_activity(policy,plant.observe(*demand(profile,t),t)).copy()
        ramp=min(t/.8,1.);activity=(1-ramp)*neutral+ramp*raw
        tape.append(activity.copy())
        tau,feet,_=plant.low_level(activity,t)
        for _ in range(5):plant.step(tau)
        qposes.append(plant.data.qpos.copy())
        if i%2==0:
            if not frames:observer=Observer(plant,anchors[0] if anchors else snapshot(plant,policy,t,i))
            frames.append(observer.read(t+.01,activity,tau,feet))
    return plant,policy,anchors,np.asarray(tape),np.asarray(qposes),np.asarray(frames)


def branch(plant,policy,anchor,profile,condition,tape,mode,direction,offset,pulse=.02,horizon=.24):
    restore(plant,policy,anchor,condition);observer=Observer(plant,anchor)
    records=[];times=[];qposes=[]
    for i in range(round(horizon/.01)):
        t=anchor["t"]+i*.01
        if mode=="feedback":
            if i%2==0:raw=policy_activity(policy,plant.observe(*demand(profile,t),t)).copy()
        else:raw=tape[anchor["index"]+i].copy()
        applied=np.clip(raw+offset*direction,0.,1.) if i*.01<pulse-1e-9 else raw.copy()
        tau,feet,_=plant.low_level(applied,t)
        if i==0:records.append(observer.read(t,applied,tau,feet));times.append(0.)
        for j in range(5):
            plant.step(tau)
            if i==0 or j==4:
                elapsed=i*.01+(j+1)*.002
                records.append(observer.read(anchor["t"]+elapsed,applied,tau,feet));times.append(elapsed)
        qposes.append(plant.data.qpos.copy())
    return np.asarray(records),np.asarray(times),np.asarray(qposes)


def directions(grouped=False):
    if not grouped:return np.eye(8).reshape(8,4,2),[f"{leg}_{role}" for leg in LEGS for role in ("S","P")]
    values=[];names=[]
    for role,k in (("S",0),("P",1)):
        for label,legs in (("left",[1,1,0,0]),("right",[0,0,1,1]),("all",[1,1,1,1]),("turn",[1,1,-1,-1])):
            d=np.zeros((4,2));d[:,k]=legs;values.append(d);names.append(label+"_"+role)
    values.append(np.tile([-1.,1.],(4,1)));names.append("forward_mix")
    values.append(np.array([[1,-1],[1,-1],[-1,1],[-1,1.]]));names.append("turn_mix")
    return np.asarray(values),names


def bundle(out,plant,policy,anchors,profile,condition,tape,prefix,epsilon=.02,pulse=.02,horizon=.24,grouped=False):
    ds,names=directions(grouped);all_frames=[];initial=[];meta=[]
    for anchor in anchors:
        modes=[]
        for mode in MODES:
            base,times,_=branch(plant,policy,anchor,profile,condition,tape,mode,np.zeros((4,2)),0.,pulse,horizon)
            branches=[base]
            for direction in ds:
                for sign in (1.,-1.):
                    frames,_,_=branch(plant,policy,anchor,profile,condition,tape,mode,direction,sign*epsilon,pulse,horizon)
                    branches.append(frames)
            modes.append(branches)
        all_frames.append(modes)
        initial.append(dict(time=anchor["t"],phase0=anchor["phase0"],index=anchor["index"]))
        meta.append(dict(time=anchor["t"],index=anchor["index"]))
    path=out/"raw"/(prefix+".npz")
    np.savez_compressed(path,frames=np.asarray(all_frames),times=times,directions=ds,
        names=np.asarray(names),anchor_times=np.asarray([a["t"] for a in anchors]),
        epsilon=epsilon,pulse=pulse,horizon=horizon)
    save(path.with_suffix(".json"),dict(profile=profile,condition=condition,anchors=initial,
         modes=MODES,branch_order=["baseline"]+[f"{name}_{s}" for name in names for s in ("plus","minus")],
         epsilon=epsilon,pulse=pulse,horizon=horizon,grouped=grouped))
    return dict(file=path.name,anchors=len(anchors),branches=len(anchors)*2*(1+2*len(ds)),
                condition=condition,probe="group" if grouped else ("step" if pulse>.02 else "pulse"),epsilon=epsilon)


def archive_source(out,prefix,anchors,tape,qposes,frames):
    np.savez_compressed(out/"sources"/(prefix+".npz"),tape=tape,qpos=qposes,frames=frames,
        integration=np.stack([a["integration"] for a in anchors]),
        anchor_indices=np.array([a["index"] for a in anchors]),torque=np.stack([a["torque"] for a in anchors]),
        qref=np.stack([a["qref"] for a in anchors]),filtered=np.stack([a["filtered"] for a in anchors]),
        neural=np.stack([a["neural"].numpy() for a in anchors]))


def job(args):
    out,kind,seed=args;torch.set_num_threads(1);rows=[];started=time.perf_counter()
    for profile in profiles(seed):
        prefix=f"{kind}_{seed}_p{profile['id']}"
        plant,policy,anchors,tape,qposes,frames=source_run(kind,seed,profile,"nominal")
        archive_source(out,prefix+"_nominal",anchors,tape,qposes,frames)
        if kind=="functional_memory" and seed==801 and profile["id"]==0:
            a=anchors[0];_,_,q=branch(plant,policy,a,profile,"nominal",tape,"feedback",np.zeros((4,2)),0.)
            difference=float(np.abs(q-qposes[a["index"]:a["index"]+len(q)]).max())
            save(out/"snapshot_validation.json",dict(unperturbed_continuation_max_qpos_difference=difference,
                scope="one necessary exact state/low-level/neural history continuation check",passed=difference<1e-10))
            if difference>=1e-10:raise RuntimeError("Snapshot continuation does not reproduce the source")
        envs=CONDITIONS if kind=="functional_memory" else ("nominal",)
        for condition in envs:
            stem=prefix+"_matched_"+condition
            rows.append(bundle(out,plant,policy,anchors,profile,condition,tape,stem))
            if kind=="functional_memory":
                chosen=[anchors[j] for j in (0,3,6,9)]
                rows.append(bundle(out,plant,policy,chosen,profile,condition,tape,stem+"_step",pulse=.4,horizon=.6))
                if condition=="nominal":rows.append(bundle(out,plant,policy,chosen,profile,condition,tape,stem+"_group",grouped=True))
                for eps in (.01,.04):
                    rows.append(bundle(out,plant,policy,[anchors[0],anchors[6]],profile,condition,tape,
                                       stem+f"_eps{eps}",epsilon=eps))
        if kind=="functional_memory":
            for condition in CONDITIONS[1:]:
                p,n,a,commands,q,f=source_run(kind,seed,profile,condition)
                archive_source(out,prefix+"_adapted_"+condition,a,commands,q,f)
                rows.append(bundle(out,p,n,a[6:],profile,condition,commands,prefix+"_adapted_"+condition))
        print(f"identified {prefix}: {len(rows)} bundles, {time.perf_counter()-started:.1f}s",flush=True)
    pd.DataFrame(rows).to_csv(out/f"{kind}_{seed}_manifest.csv",index=False)
    return rows


def initialize(out):
    out.mkdir(parents=True,exist_ok=False)
    for name in ("raw","sources","source"):(out/name).mkdir()
    for file in HERE.glob("*.py"):shutil.copy2(file,out/"source"/file.name)
    for file in ("policy.py", "statistics.py"):
        shutil.copy2(HERE.parent/file,out/"source"/file)
    shutil.copy2(HERE/"identification_protocol.md",out/"source/identification_protocol.md")
    save(out/"protocol.json",dict(date="2026-11-03",source_study=str(STUDY),methods=METHODS,seeds=SEEDS,
        settings=asdict(Settings()),source_seed=658101,conditions=CONDITIONS,modes=MODES,epsilon=.02,
        primary_pulse_seconds=.02,primary_horizon_seconds=.24,step_pulse_seconds=.4,step_horizon_seconds=.6,
        scale_epsilons=[.01,.04],no_training=True,no_controller_decoder_low_level_changes=True,
        comparison="exact cloned state; nominal tape vs physical-feedback continuation; readout bias not recurrent-state lesion"))
    save(out/"schema.json",dict(fields=[dict(name=n,start=SLICES[n].start,stop=SLICES[n].stop) for n,_ in FIELDS],
        axes="initial yaw-aligned world frame: x forward,y left,z up; actual joint order FL,RL,FR,RR",
        field_frames=dict(base_v="initial-yaw axes",com_v="initial-yaw axes",omega="initial-yaw axes",
            foot_force="initial-yaw axes",foot_moment="about whole robot COM in initial-yaw axes",
            ground_force="initial-yaw axes",ground_moment="about whole robot COM in initial-yaw axes",
            foot_world="absolute world positions",foot_target="current body-frame target positions",
            rpy="actual world roll/pitch/yaw angles",q="actual joint angles",dq="joint angular velocities"),
        observer="mj_copyData to scratch then mj_forward and mj_subtreeVel; observer does not modify integration data",
        force_convention_source="https://mujoco.readthedocs.io/en/latest/programming/simulation.html",
        force_definition="floor-to-robot force; moment about whole robot COM including contact torque; other ground contacts separate"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["init","pilot","run"]);parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=3);args=parser.parse_args()
    if args.stage=="init":initialize(args.output)
    elif args.stage=="pilot":
        torch.set_num_threads(1);profile=profiles(801)[0]
        p,n,a,t,q,f=source_run("functional_memory",801,profile,"nominal")
        result,_,replay=branch(p,n,a[0],profile,"nominal",t,"feedback",np.zeros((4,2)),0.)
        difference=float(np.abs(replay-q[a[0]["index"]:a[0]["index"]+len(replay)]).max())
        save(args.output/"pilot.json",dict(continuation_max_qpos_difference=difference,
            vertical_ground_force=float(result[:,SLICES["ground_force"]][:,2].mean()),mass_times_gravity=p.mass*9.81,
            source_anchors=len(a),source_frames=f.shape,passed=difference<1e-10))
        print((args.output/"pilot.json").read_text(),flush=True)
    else:
        started=time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows=[r for bundle_rows in executor.map(job,[(args.output,k,s) for k in METHODS for s in SEEDS]) for r in bundle_rows]
        pd.DataFrame(rows).to_csv(args.output/"manifest.csv",index=False)
        save(args.output/"execution.json",dict(status="physical experiments complete",bundles=len(rows),
            branches=sum(r["branches"] for r in rows),wall_seconds=time.perf_counter()-started))


if __name__=="__main__":main()
