"""Replay each decision with matching recurrent state and intent randomness to separate local-goal and braking effects."""
from pathlib import Path

import numpy as np
import torch
import argparse

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.wall_handoff import FAMILIAR, RUN, WEIGHT, archive, counterfactual, read, save_json


def trace_from(source):
    raw=read(Path(source).with_suffix(".json"))
    return read(raw["controller"]["trace"])


def describe(net,action,signals):
    dirs=net.directions
    population=signals["local_goal_population"][0]
    field=signals["local_goal_resultant"][0]
    return dict(command=action[0].tolist(),resultant=field.tolist(),alignment=signals["goal_alignment"].item(),
        drive=signals["sampled_motor_drive"].item(),inhibition=signals["sampled_motor_inhibition"][0].tolist(),
        intention=signals["intent"].item(),forward_half_mass=population[dirs[:,0]>.01].sum().item(),
        rear_half_mass=population[dirs[:,0]<-.01].sum().item(),both_side_bins_mass=population[dirs[:,0].abs()<=.01].sum().item())


@torch.inference_mode()
def replay(net,source,seed,selected,trace=None):
    if trace is None:
        trace=trace_from(source)
    state=net.initial(1)
    rng=torch.Generator().manual_seed(seed+100)
    error=0.
    cases={}
    for i,s in enumerate(trace):
        tick=round(s["time_s"]/.02)
        ego=torch.as_tensor(s["observation"],dtype=torch.float32).unsqueeze(0)
        boxes=torch.as_tensor(s["objects"],dtype=torch.float32).unsqueeze(0)
        before=state
        dt=round(s["time_s"]-trace[i-1]["time_s"],2) if i else net.p.step_s
        draw=rng.get_state()
        a,state,diag=net.step(ego,boxes,before,dt,generator=rng)
        error=max(error,float(np.max(np.abs(a[0].numpy()-s["command"]))))
        if tick in selected:
            j=s["wall_slot"] if "wall_slot" in s else s["evaluation_object_names"].index("wall_2")
            if j<0:
                raise ValueError("The selected decision has no measured second wall")
            v=dict(full=describe(net,a,diag))
            for mode in ("hidden","body_drop","body_only","alignment_drop","steer_drop","brake_drop"):
                other=torch.Generator()
                other.set_state(draw)
                action,_,sig=counterfactual(net,net.step,ego,boxes,before,dt,other,j,mode)
                v[mode]=describe(net,action,sig)
            cases[tick]=v
        if tick>=max(selected):
            break
    if set(cases)!=set(selected) or error>1e-5:
        raise ValueError(f"Frozen replay mismatch: {error}, {list(cases)}")
    return dict(steps=i+1,maximum_command_error=error,decisions=cases)


def run():
    torch.set_num_threads(1)
    model=model_from_checkpoint(torch.load(WEIGHT,map_location="cpu",weights_only=True)).eval()
    prior=archive("frozen_failure_study")["episodes"]
    rows={}
    for seed in FAMILIAR:
        for end in (2.,4.,5.5):
            row=prior[f"far_{seed}_hide_second_until_{end}"]
            key=f"{seed}_return_{end}"
            result=replay(model,row["source"],seed,[round(end/.02)+2])
            restored=next(iter(result["decisions"].values()))
            ref=prior[f"far_{seed}_hide_second"]
            with np.load(ref["source"]) as a:
                j=np.flatnonzero(np.rint(a["time"]/.02)==round(end/.02)+2)[0]
                np.testing.assert_allclose(restored["hidden"]["command"],a["command"][j],atol=1e-5,rtol=0)
            rows[key]=result
    natural=read(RUN/"natural.json")
    for k,r in natural.items():
        seed,side,first,gap=k.split("_")
        if gap!="1.8":
            continue
        trace=trace_from(r["source"])
        with np.load(r["source"]) as a:
            i=np.flatnonzero(a["pose"][:,0]>=float(first)-.4)[0]
            start=a["time"][i]+.02
        # Same progress gate for both layouts; first substantial reverse command in the encounter.
        decision=next(s for s in trace if start<=s["time_s"]<start+12 and s["command"][0]<-.04)
        rows[k]=replay(model,r["source"],int(seed),[round(decision["time_s"]/.02)])
    save_json(RUN/"signals.json",rows)


@torch.inference_mode()
def save_pivot_states():
    torch.set_num_threads(1)
    net=model_from_checkpoint(torch.load(WEIGHT,map_location="cpu",weights_only=True)).eval()
    signals=read(RUN/"signals.json")
    rows=read(RUN/"natural.json")
    states={}
    for k,r in rows.items():
        if k not in signals:
            continue
        end=int(next(iter(signals[k]["decisions"])))
        tr=trace_from(r["source"])
        state=net.initial(1)
        rng=torch.Generator().manual_seed(int(k.split("_")[0])+100)
        for i,s in enumerate(tr):
            tick=round(s["time_s"]/.02)
            if tick==end:
                states[k]=dict(tick=tick,before=[x.tolist() for x in state[:4]])
            dt=round(s["time_s"]-tr[i-1]["time_s"],2) if i else net.p.step_s
            action,state,_=net.step(torch.tensor([s["observation"]]),torch.tensor([s["objects"]]),state,dt,generator=rng)
            np.testing.assert_allclose(action[0].numpy(),s["command"],rtol=0,atol=1e-5)
            if tick==end:
                break
    save_json(RUN/"pivot_states.json",states)


def verify_archive():
    from channel_competition.wall_handoff import EVIDENCE
    torch.set_num_threads(1)
    net=model_from_checkpoint(torch.load(WEIGHT,map_location="cpu",weights_only=True)).eval()
    report=read(EVIDENCE/"wall_handoff_01.json")
    count=0
    with np.load(report["neural_inputs"]) as a:
        for k,expected in report["same_state"].items():
            trace=[dict(time_s=t,observation=o,objects=b,command=c,wall_slot=j) for t,o,b,c,j in zip(
                *(a[k+"_"+field] for field in ("time","ego","boxes","command","wall_slot")),strict=True)]
            selected=[int(t) for t in expected["decisions"]]
            actual=replay(net,None,int(k.split("_")[0]),selected,trace)
            for tick in selected:
                for mode,values in expected["decisions"][str(tick)].items():
                    np.testing.assert_allclose(actual["decisions"][tick][mode]["command"],values["command"],
                                               atol=1e-5,rtol=0)
                    count+=1
    print(f"{count} same-state actions reproduced from the archived inputs.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states",action="store_true")
    parser.add_argument("--verify-archive",action="store_true")
    args=parser.parse_args()
    if args.verify_archive:
        verify_archive()
    elif args.states:
        save_pivot_states()
    else:
        run()

