"""Fit two localized readouts on aligned decision states and archived continuation returns."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.passage_recovery import FlyPassageRecoveryNetwork
from channel_competition.passage_recovery_learning import ARCHIVE,BASE,EVIDENCE,read
from channel_competition.passage_response_learning import decisions
from channel_competition.retention_learning import save_student
from common.experiment import save_json


PACK = EVIDENCE/"passage_recovery_01_training.npz"
GROUPS = ("before_collision","safe_handoff","protected_cross","protected_cross_a","protected_phase")


def student():
    payload = torch.load(BASE,map_location="cpu",weights_only=True)
    parent = model_from_checkpoint(payload)
    net = FlyPassageRecoveryNetwork(parent.p)
    net.load_state_dict({**net.state_dict(),**parent.state_dict()})
    net.requires_grad_(False)
    return net


def early_examples(net,archive,survey):
    examples = {}
    for panel,key,label in ((archive["fresh_episodes"],"four_c",1),(archive["fresh_episodes"],"four_b",0),
                             (archive["known_episodes"],"prev_four_a",0),(archive["known_episodes"],"prev_four_b",0),
                             (survey,"approach_2",0)):
        ref = panel["v36"][key]
        if (ref["safe"],panel["v35"][key]["safe"]) != (not label,bool(label)):
            raise ValueError("Expected opposite four-wall outcomes on "+key)
        trace = [s for s in decisions(ref) if s["time_s"]<3.94]
        ego = torch.tensor([s["observation"] for s in trace])
        objects = torch.tensor([s["objects"] for s in trace])
        held = torch.tensor([[0.]]+[s["intent"] for s in trace[:-1]])
        local = net.local_geometry(ego,objects)
        cue = net.early_cue(local,held)
        nearby = local[...,1]*local[...,2]
        nearest = (nearby==nearby.amax(-1,keepdim=True))*local[...,1]
        effective = (held.abs()>F.softplus(net.raw_held_limit))
        peak,tick = (cue*nearest*effective).amax(-1).max(0)
        examples[key] = (peak.item(),label,trace[tick.item()]["time_s"])
    return examples


def observed_boxes(step):
    boxes = np.array(step["objects"],np.float32)
    if boxes.shape[-1]==12:
        keys = np.zeros((len(boxes),1),np.float32)
        ids = step["object_identities"]
        keys[:len(ids),0] = ids
        boxes = np.concatenate((boxes,keys),axis=1)
    return boxes


@torch.no_grad()
def examples(net,teacher,row,group):
    positive = group in GROUPS[:2]
    end = 35.14 if positive else 111.
    trace = [s for s in decisions(row) if s["time_s"]<=end]
    ego = torch.tensor([s["observation"] for s in trace])
    boxes = torch.from_numpy(np.stack([observed_boxes(s) for s in trace]))
    feat,_ = net.features(ego,boxes)
    state = net.initial(1)
    rng = torch.Generator().manual_seed(row["intent_seed"])
    teacher_rng = torch.Generator().manual_seed(row["intent_seed"])
    teacher_state = teacher.initial(1)
    groups = {}
    def add(key,value):
        groups.setdefault(key,[]).append(value.detach().cpu().numpy())
    parity = []
    for i,s in enumerate(trace):
        old = state
        mean,_,state,diag = net.dynamics(feat[i:i+1],state,with_value=False,sample_intent=True,renewal=True,generator=rng)
        command = net.motor_command(mean,diag)
        recorded = torch.tensor([s["command"]])
        target = recorded
        if group=="before_collision":
            target,teacher_state,_ = teacher.step(ego[i:i+1],boxes[i:i+1,:,:12].contiguous(),teacher_state,generator=teacher_rng)
        if group!="safe_handoff" or s["time_s"]<32.04-1e-6:
            parity.append((command-recorded).abs().max().item())
        if positive and s["time_s"]<32.04-1e-6:
            continue
        if (diag["yield_memory"]*diag["passage_activity"]).max().item()<.001:
            continue
        add("features",feat[i:i+1])
        for j,st in enumerate(old):
            add("state_"+str(j),st)
        add("held",diag["intent"])
        add("refresh",diag["intent_refresh"])
        add("parent",command)
        add("target",target)
        add("times",torch.tensor([s["time_s"]]))
    if not groups:
        raise ValueError("No learnable forward-withdrawal states on "+group)
    if max(parity)>5e-5:
        raise ValueError(f"Parent replay mismatch on {group}: {max(parity)}")
    return {k:np.concatenate(v,axis=0) for k,v in groups.items()},max(parity)


def pack(folder):
    old = read(ARCHIVE)
    net = student()
    teacher = model_from_checkpoint(torch.load(old["freeze"]["family_references"]["mixed"],map_location="cpu",weights_only=True))
    early = early_examples(net,old,read(folder/"survey.json"))
    arrays = dict(early_names=np.array(list(early)),early_values=np.array(list(early.values()),np.float32))
    branches = read(folder/"branches.json")
    row = next(r for r in branches if r["first"]=="v36" and r["after"]=="v15" and r["station"]==13.)
    if not row["safe"]:
        raise ValueError("The selected late v15 handoff did not clear the course")
    base = old["known_episodes"]["v36"]
    samples = (old["fresh_episodes"]["v36"]["cross"],row,base["crossing_118203"],base["crossing_a"],base["new_phase_right"])
    for key,source in zip(GROUPS,samples,strict=True):
        items,error = examples(net,teacher,source,key)
        arrays.update({key+"/"+k:v for k,v in items.items()})
        arrays[key+"/replay_error"] = np.array(error)
    np.savez_compressed(PACK,**arrays)


def fit(folder):
    torch.set_num_threads(1)
    if not PACK.exists():
        pack(folder)
    net = student()
    with np.load(PACK) as saved:
        early = torch.from_numpy(saved["early_values"])
        names = saved["early_names"].tolist()
        group = {name:{k.split("/")[1]:torch.from_numpy(saved[k]) for k in saved.files if k.startswith(name+"/")}
                 for name in GROUPS}
    params = (net.early_log_gain,net.early_midpoint)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params,lr=.045)
    for _ in range(90):
        logits = net.early_log_gain.exp()*(early[:,0]-net.early_midpoint)
        e = F.binary_cross_entropy_with_logits(logits,early[:,1],reduction="none")
        loss = .5*(e[0]+e[1:].mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    metrics = dict(parent=BASE.as_posix(),data=PACK.as_posix(),early_updates=90,early_midpoint=net.early_midpoint.item(),
                   early_gain=net.early_log_gain.exp().item(),early_examples=dict(zip(names,early.tolist(),strict=True)))
    net.requires_grad_(False)
    net.forward_context.requires_grad_(True)
    net.forward_bias.requires_grad_(True)
    net.cross_mix.fill_(1.)
    opt = torch.optim.Adam([net.forward_context,net.forward_bias],lr=.05)
    tensors = {k:torch.cat([g[k] for g in group.values()]) for k in group[GROUPS[0]] if k!="replay_error"}
    sizes = [len(g["held"]) for g in group.values()]
    count_states = len(net.initial(1))
    states = tuple(tensors["state_"+str(j)] for j in range(count_states))
    def losses():
        mean,_,_,diag = net.dynamics(tensors["features"],states,with_value=False,intent=tensors["held"],refresh=tensors["refresh"])
        command = net.motor_command(mean,diag)
        forward = (command[:,0]-tensors["target"][:,0]).square()
        return torch.stack([sub.mean() for sub in forward.split(sizes)])
    then = perf_counter()
    for i in range(90):
        error = losses()
        objective = error[:2].mean()+error[2:].mean()
        if i==0:
            first = error.tolist()
        opt.zero_grad()
        objective.backward()
        opt.step()
    metrics.update(forward_updates=90,forward_fit_s=perf_counter()-then,sizes=dict(zip(GROUPS,sizes,strict=True)),
        initial_mse=first,final_mse=losses().tolist(),forward_bias=net.forward_bias.item(),
        forward_weights=net.forward_context.tolist(),replay_error={k:v["replay_error"].item() for k,v in group.items()})
    save_json(folder/"fit.json",metrics)
    for name,early_on,cross_on,carry in (("early",1.,0.,1.),("yield",0.,1.,1.),("combined",1.,1.,1.),
                                        ("brief",1.,1.,0.)):
        net.early_mix.fill_(early_on)
        net.cross_mix.fill_(cross_on)
        net.carry_early.fill_(carry)
        save_student(folder/(name+".pt"),net,dict(metrics,candidate=name))
