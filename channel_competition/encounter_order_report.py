"""Archive crossing order, physical command replays, local interventions and first-wall observations."""
from pathlib import Path
from functools import partial
from unittest.mock import patch
import numpy as np
import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.encounter_order import (
    EVIDENCE,RUN,SEEDS,WEIGHT,competing_background,load_path,object_motion,outcome,read,save_json)


def record(item):
    return read(Path(item["source"]).with_suffix(".json"))


def passage_change(item,ref):
    t,pose,actor,cmd,vel = load_path(record(item))
    u,base,_,base_cmd,base_vel = load_path(record(ref))
    n = min(len(t),len(u))
    np.testing.assert_array_equal(t[:n],u[:n])
    dt = np.abs(cmd[:n]-base_cmd[:n]).max(1)
    idx = np.flatnonzero(dt>1e-4)
    cross = item["robot_crossing"]
    window = (t[:n]>=item["onset_s"]) & (t[:n]<=min(cross[0],ref["robot_crossing"][0]))
    first = int(idx[0]) if len(idx) else None
    trace = read(record(item)["controller"]["trace"])
    visible = [s for s in trace if item["onset_s"]<=s["time_s"]<=cross[0] and "restart_3" in s["evaluation_object_names"]]
    cue = next((s for s in visible if s["motion_reliability"][s["evaluation_object_names"].index("restart_3")]>.2),None)
    return dict(crossing_delay_s=cross[0]-ref["robot_crossing"][0],crossing_y_change_m=cross[1]-ref["robot_crossing"][1],
                initial_command_change_s=None if first is None else float(t[first]-.02),
                first_motion_reliable_s=None if cue is None else cue["time_s"],
                mean_forward_command_change_mps=float((cmd[:n,0]-base_cmd[:n,0])[window].mean()) if window.any() else None,
                max_slowdown_mps=float((base_cmd[:n,0]-cmd[:n,0])[window].max()) if window.any() else None,
                mean_body_forward_change_mps=float((vel[:n,0]-base_vel[:n,0])[window].mean()) if window.any() else None)


def replay_checks(item,ref):
    with np.load(item["source"]) as a, np.load(ref["source"]) as b:
        n=min(len(a["time"]),len(b["time"]))
        np.testing.assert_array_equal(a["time"][:n],b["time"][:n])
        np.testing.assert_array_equal(a["command"][:n],b["command"][:n])
        if n<len(a["time"]):
            raise ValueError("Delayed-release command stream ended before the test episode")
    return n


@torch.no_grad()
def wall_rows(old):
    net=model_from_checkpoint(torch.load(WEIGHT,map_location="cpu",weights_only=True)).eval()
    inputs=dict(old["mechanisms"]["v37"])
    source={k:inputs[k] for k in ("target_four","four_a","four_b","far")}
    source.update({"shift_"+k:v for k,v in old["wall_neighbors"]["v37"].items()})
    results={}
    for k,data in source.items():
        row=record(data)
        wall=next(o for o in row["spec"]["objects"] if o["name"]=="wall_1")
        with np.load(data["source"]) as a:
            times=a["time"]+.02
            pose=a["pose"]
        samples=read(row["controller"]["trace"])
        first_clear=row["true_object_passages"]["wall_1"]["first_tail_clear_s"]
        end=min(15.,first_clear or 15.)
        steps=[s for s in samples if s["time_s"]<=end]
        boxes=torch.tensor([s["objects"] for s in steps])
        held=torch.tensor([[0.]]+[s["intent"] for s in steps[:-1]])
        ego=torch.tensor([s["observation"] for s in steps])
        geom=net.local_geometry(ego,boxes)
        cues=net.early_cue(geom,held)
        distances=geom[...,2]*geom[...,1]
        nearest=distances.argmax(-1)
        probes=[]
        for n,s in enumerate(steps):
            j=int(nearest[n])
            names=s["evaluation_object_names"]
            if j>=len(names) or names[j]!="wall_1":
                continue
            t=s["time_s"]
            tick=max(0,int(np.searchsorted(times,t,side="right"))-1)
            side=float(np.sign(wall["center"][1])*-1)
            lateral=side*(pose[tick,1]-pose[max(0,tick-50),1])
            probes.append(dict(t=t,range_x_m=float(wall["center"][0]-pose[tick,0]),tip_body_xy=geom[n,j,10:12].tolist(),
                held=float(held[n,0]),cue=float(cues[n,j]),permission=s["wall_entry_permission"],
                lateral_toward_open_side_last_s_m=float(lateral),forward_command=s["command"][0]))
        stations={}
        for station in (2.,1.5,1.,.5):
            val=next((v for v in probes if v["range_x_m"]<=station),None)
            if val is not None: stations[str(station)]=val
        first=next((v for v in probes if .5+float(net.early_log_gain.exp())*(v["cue"]-float(net.early_midpoint))>0),None)
        variant_data=old["wall_neighbors"] if k.startswith("shift_") else old["mechanisms"]
        key=k.removeprefix("shift_")
        off=variant_data["early_off"][key]
        with np.load(data["source"]) as a,np.load(off["source"]) as b:
            n=min(len(a["time"]),len(b["time"]))
            changed=np.flatnonzero(np.any(a["command"][:n]!=b["command"][:n],axis=1))
            changed_s=float(a["time"][changed[0]]) if len(changed) else None
        results[k]=dict(safe=data["safe"],early_off_safe=off["safe"],first_clear_s=first_clear,
            first_cue_opening=first,first_motor_difference_s=changed_s,
            approach_stations=stations,nearest_wall_peak_cue=max(v["cue"] for v in probes))
    return results


@torch.inference_mode()
def selective_signals(row,cut):
    net=model_from_checkpoint(torch.load(WEIGHT,map_location="cpu",weights_only=True)).eval()
    state=net.initial(1)
    rng=torch.Generator().manual_seed(row["seed"]+100)
    other=torch.Generator()
    trace=read(record(row)["controller"]["trace"])
    samples=[]
    for i,s in enumerate(trace):
        t=s["time_s"]
        if t>=cut["start"]+3:
            break
        ego=torch.tensor([s["observation"]])
        boxes=torch.tensor([s["objects"]])
        dt=round(t-trace[i-1]["time_s"],2) if i else net.p.step_s
        before=state
        other.set_state(rng.get_state())
        u,state,d=net.step(ego,boxes,state,dt,generator=rng)
        np.testing.assert_allclose(u[0].numpy(),s["command"],rtol=0,atol=1e-5)
        if t<cut["start"] or cut["key"] not in s["object_identities"]:
            continue
        mask=boxes[...,12]==cut["key"]
        same=partial(competing_background,object_motion.object_history,mask)
        with patch.object(object_motion,"object_history",same):
            alt,_,v=net.step(ego,boxes,before,dt,generator=other)
        delta=(d["object_response"]-v["object_response"]).abs()
        others=(boxes[...,12]>0)&~mask
        is_mover=torch.zeros_like(mask)
        for j,name in enumerate(s["evaluation_object_names"]):
            is_mover[0,j]=name in ("restart_1","restart_2")
        samples.append(dict(t=t,target_response_change=float(delta[mask].item()),
            other_objects=int(others.sum()),other_movers=int(is_mover.sum()),
            largest_other_response_change=float(delta.masked_fill(~others,0.).max()),
            command_change=(u-alt)[0].tolist()))
    return samples


def plot(plan,rows,branches):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(order,commands)=plt.subplots(1,2,figsize=(10.3,4.1),layout="constrained")
    for seed,color,symbol in zip(SEEDS,("#176a79","#a94b28"),("o","^")):
        keys=sorted((k for k in plan if plan[k]["seed"]==seed),key=lambda k:plan[k]["nominal_margin_s"])
        order.plot([plan[k]["nominal_margin_s"] for k in keys],[rows[k]["margin_s"] for k in keys],
                   color=color,marker=symbol,label=str(seed))
    order.axhline(0,color=".45",ls="--",lw=1)
    order.set(xlabel="Nominal actor arrival minus robot arrival (s)",ylabel="Realized actor arrival minus robot arrival (s)",
              title="Third mover at the crossing")
    order.legend(title="Sensor / body seed")
    key=f"{SEEDS[1]}_late"
    for name,data,color in (("v37",rows[key],"#176a79"),("Target drive removed",branches[key+"_remove_drive"],"#a94b28")):
        t,pose,actor,cmd,vel=load_path(record(data))
        use=(t>=21.9)&(t<=25.)
        commands.step(t[use]-.02,cmd[use,0],where="post",color=color,label=name)
        if data["contact"]:
            when=data["contact"][0]["physics_time_s"]
            commands.axvline(when,color=color,ls=":",lw=1)
            commands.text(when-.02,.06,"contact",ha="right",color=color)
    commands.axvline(branches[key+"_remove_drive"]["prefix"]["end_exclusive_s"],ls="--",color=".55",lw=1)
    commands.set(xlabel="Simulation time (s)",ylabel="Forward command (m/s)",title="134102, late release")
    commands.legend(loc="lower left",bbox_to_anchor=(0,.13))
    for ax in (order,commands): ax.grid(axis="y",alpha=.2)
    output=EVIDENCE/"encounter_order_01.png"
    fig.savefig(output,dpi=160)
    plt.close(fig)
    return output.as_posix()


def report():
    torch.set_num_threads(1)
    old=read(EVIDENCE/"frozen_comparison_01.json")
    previous=EVIDENCE/"encounter_order_01.json"
    history_rows={k:v for k,v in old["episodes"]["v37"].items() if k in old["protocol"]["groups"]["mixed"]}
    history_rows.update({k:old["mechanisms"]["v37"][k] for k in ("target_early","target_late")})
    history_rows.update({k:v for k,v in old["extension"]["v37"].items() if k.startswith("onset")})
    if all(Path(v["source"]).is_file() for v in history_rows.values()):
        historical={k:outcome(record(v)) for k,v in history_rows.items()}
    else:
        historical=read(previous)["historical"]
    plan={**read(RUN/"plan.json"),**read(RUN/"boundary_plan.json")}
    rows={**read(RUN/"sweep.json"),**read(RUN/"boundary.json")}
    refs={s:read(RUN/f"reference_{s}"/"outcome.json") for s in SEEDS}
    replays=read(RUN/"replay.json")
    for key,row in rows.items():
        ref=refs[row["seed"]]
        row["compared_with_delayed"]=passage_change(row,ref)
        item=replays[key+"_replay"]
        item["exact_reference_command_ticks"]=replay_checks(item,ref)
    branches={**read(RUN/"branches.json"),**read(RUN/"followup.json")}
    first_plan=RUN/"branches_plan.json"
    cuts={**read(first_plan if first_plan.exists() else RUN/"branch_plan.json"),**read(RUN/"followup_plan.json")}
    for k,r in branches.items():
        key=k.rsplit("_"+cuts[k]["kind"],1)[0]
        native=rows[key]
        with np.load(r["source"]) as a,np.load(native["source"]) as b:
            n=min(len(a["time"]),len(b["time"]))
            delta=a["command"][:n]-b["command"][:n]
            change=np.flatnonzero(np.any(abs(delta)>1e-5,axis=1))
            r["first_motor_difference_s"]=float(a["time"][change[0]]) if len(change) else None
            r["max_closed_loop_command_delta"]=np.abs(delta).max(0).tolist()
    mirror=read(RUN/"mirror.json")
    mirror_cuts=read(RUN/"mirror_cuts.json")
    controls=read(RUN/"control.json")
    extra_cuts={**read(RUN/"mirror_cuts_plan.json"),**read(RUN/"control_plan.json")}
    for key,intervention in {**branches,**controls,**mirror_cuts}.items():
        cut=cuts[key] if key in cuts else extra_cuts[key]
        def previous_decision(source):
            trace=read(record(source)["controller"]["trace"])
            return next(s for s in reversed(trace) if s["time_s"]<cut["start"])
        decision=previous_decision(intervention)
        if decision!=previous_decision(cut["reference"]):
            raise ValueError("Last neural decision before intervention differed for "+key)
        intervention["prefix"]["identical_last_neural_record_s"]=decision["time_s"]
    walls=wall_rows(old) if all(Path(v["source"]).is_file() for arm in ("v37","early_off") for v in
                               (*old["wall_neighbors"][arm].values(),*old["mechanisms"][arm].values())) else read(previous)["first_wall"]
    n_runs=len(rows)+len(refs)+len(branches)+len(replays)+len(mirror)+len(mirror_cuts)+len(controls)
    signals={k:selective_signals(v,cuts[k+"_share_background"]) for k,v in rows.items()}
    arrays={}
    groups=dict(native=rows,replay=replays,interventions=branches,mirror=mirror,mirror_cuts=mirror_cuts,
                controls=controls,reference={str(k):v for k,v in refs.items()})
    simulator_s=worker_s=0.
    for group,items in groups.items():
        for k,v in items.items():
            physical=record(v)
            simulator_s+=physical["simulated_seconds"]
            worker_s+=physical["wall_seconds"]
            path=load_path(physical)
            for field,values in zip(("time","pose","actor_xy","command","twist"),path,strict=True):
                arrays[f"{group}/{k}/{field}"]=values.astype(np.float32)
    packet=EVIDENCE/"encounter_order_01_paths.npz"
    np.savez_compressed(packet,**arrays)
    counts={g:len(items) for g,items in groups.items()}
    save_json(EVIDENCE/"encounter_order_01.json",dict(weights=WEIGHT.as_posix(),updates=0,physical_episodes=n_runs,
        counts=counts,simulated_seconds=simulator_s,worker_seconds=worker_s,
        protocol=dict(platform="legged Go2 MuJoCo",deadline_s=110,stop_on_contact=True,
            design="Two paired new seeds on the original layout. Three prespecified margins (-2,0,+2 s) anchored to each seed's v37 delayed-release crossing. Two exploratory intermediate margins (+0.6,+1.2 s). Fixed absolute release times from the first discovery seed tested on two new seeds and mirrored geometry.",
            intervention="Identical v37 weights, random seeds and executed prefix. Freeze target track key from the first observed reliability above 0.2 at or after release, before tail clear. Intervene for 3 s, check simulation identities offline. Velocity masking zeros the two measured target velocity features including their use in age compensation. Controls mask the second mover at the same time for the same nominal duration while tracked.",
            frozen_command_replay="Physically apply v37's delayed-release commands at the same ticks, with the third mover executing the test schedule. Verification counts in the report cover the entire replay. Full passages and physical contacts are measured separately from order."),
        historical=historical,conditions=plan,reference=refs,native=rows,replay=replays,branch_plans=cuts,interventions=branches,
        mirror_plan=read(RUN/"mirror_plan.json"),mirror=mirror,mirror_cuts=mirror_cuts,
        mirror_intervention_plan=read(RUN/"mirror_cuts_plan.json"),other_velocity_control=controls,
        other_velocity_plan=read(RUN/"control_plan.json"),same_state_background=signals,
        first_wall=walls,figure=plot(plan,rows,branches),paths=packet.as_posix(),
        definitions="For restart scenes, nominal margin uses the late-release robot center crossing and its y-coordinate. Realized margin uses actual robot center crossing and the outbound actor-center crossing at that realized ordinate. Positive means robot first. Crossings after episode end are scheduled and marked unobserved. For old periodic crossings use the nearest scheduled traversal, retaining both neighboring passages. Actual MuJoCo contacts and whole-region passage define safety independently of center order. Historical first-wall approach uses first 15 s or first tail clearance, whichever occurs first."))


if __name__=="__main__":
    report()

