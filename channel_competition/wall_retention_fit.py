"""Short fixed-observation policy rollouts through a fitted planar Go2 response."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.passage_response_learning import decisions
from channel_competition.retention_learning import save_student
from channel_competition.wall_retention import FlyWallRetentionNetwork
from channel_competition.wall_retention_learning import BASE, GLOBAL, EVIDENCE, SOURCE, read
from common.experiment import save_json


DATA = EVIDENCE / "wall_retention_01_demos.npz"
HORIZON = 8
BATCH = 48
UPDATES = 48


def collect():
    old = read(SOURCE)
    surface = old["surface_full"]["episodes"]
    glob = old["global_full"]["episodes"]
    # Hold out whole streams, including a static and a crossing episode.
    rows = {"g_target":old["compare_global"]["global"]["four_walls"], "g_static":glob["four_walls_118201"],
            "s_phase":surface["new_phase_right"], "s_restart":surface["restart_left"],
            "g_val":glob["new_four_walls"], "s_val":surface["crossing_a"]}
    arrays = {}
    for key, row in rows.items():
        trace = decisions(row)
        times = np.array([s["time_s"] for s in trace])
        np.testing.assert_allclose(np.diff(times), .1, atol=1e-7)
        for name in ("observation","objects","intent","intent_refresh","command"):
            arrays[key+"/"+name] = np.array([s[name] for s in trace], dtype=np.float32)
        # Physical recordings label the end of a 20 ms tick with its start time.
        with np.load(row["source"]) as raw:
            ticks = np.rint((times-raw["time"][0])/.02).astype(int)
            np.testing.assert_allclose(raw["time"][ticks], times, atol=1e-7)
            arrays[key+"/pose"] = raw["pose"][np.maximum(ticks-1, 0)].astype(np.float32)
        arrays[key+"/seed"] = np.array([row["seed"],row["intent_seed"]])
    np.savez_compressed(DATA, **arrays)


def make_student():
    parent = model_from_checkpoint(torch.load(BASE,map_location="cpu",weights_only=True))
    student = FlyWallRetentionNetwork(parent.p)
    student.load_state_dict({**student.state_dict(), **parent.state_dict()})
    student.requires_grad_(False)
    student.retention_slope.requires_grad_(True)
    student.retention_bias.requires_grad_(True)
    return student


def body_velocity(pose):
    delta = pose[1:]-pose[:-1]
    c, s = pose[:-1, 2].cos(), pose[:-1, 2].sin()
    return torch.stack((c*delta[:, 0]+s*delta[:, 1], -s*delta[:, 0]+c*delta[:, 1],
                        torch.atan2(delta[:, 2].sin(),delta[:, 2].cos())), -1) / .1


def plant_terms(velocity, action):
    return torch.cat((velocity, action, action*action.abs(), action[..., :1]*action[..., 1:],
                      torch.ones_like(action[..., :1])), -1)


def advance(pose, velocity):
    yaw = pose[:, 2]
    c, s = yaw.cos(), yaw.sin()
    x, y, w = velocity.unbind(-1)
    return pose + .1*torch.stack((c*x-s*y, s*x+c*y, w), -1)


@torch.no_grad()
def prepare():
    student = make_student()
    groups = []
    with np.load(DATA) as archive:
        for key in sorted({name.split("/")[0] for name in archive.files}):
            def field(name):
                return torch.from_numpy(archive[key+"/"+name])
            model = model_from_checkpoint(torch.load(GLOBAL if key.startswith("g") else BASE,
                                                    map_location="cpu",weights_only=True))
            ego, boxes = field("observation"), field("objects")
            teacher, _ = model.features(ego, boxes)
            features, _ = student.features(ego, boxes)
            state = model.initial(1)
            series = [[] for _ in state]
            commands = []
            held, refresh = field("intent"), field("intent_refresh")
            for i in range(len(ego)):
                for stack, value in zip(series,state,strict=True):
                    stack.append(value)
                mean, _, state, neural = model.dynamics(teacher[i:i+1],state,with_value=False,
                                                         intent=held[i:i+1],refresh=refresh[i:i+1])
                commands.append(model.motor_command(mean,neural))
            error = (torch.cat(commands)-field("command")).abs().max().item()
            if error > 3e-5:
                raise ValueError(f"Teacher command replay mismatch in {key}: {error}")
            groups.append(dict(key=key, features=features, held=held, refresh=refresh,
                states=tuple(torch.cat(s) for s in series), pose=field("pose"), action=field("command"),
                velocity=body_velocity(field("pose")), replay_error=error))
    return groups


def indices(group):
    # Skip the initial warmup tick; every initial velocity then has a full interval.
    return torch.arange(2, len(group["pose"])-HORIZON)


def fit_body(groups):
    training = [g for g in groups if not g["key"].endswith("_val")]
    terms = torch.cat([plant_terms(g["velocity"][1:-1], g["action"][2:-1]) for g in training]).double()
    target = torch.cat([g["velocity"][2:] for g in training]).double()
    return torch.linalg.lstsq(terms, target).solution.float()


@torch.no_grad()
def body_errors(g, plant):
    idx = indices(g)
    start = g["pose"][idx]
    actual = g["pose"][idx+HORIZON]
    metrics = {}
    for label in ("fitted", "constant_velocity"):
        pose, velocity = start, g["velocity"][idx-1]
        for t in range(HORIZON):
            if label=="fitted":
                velocity = plant_terms(velocity, g["action"][idx+t]) @ plant
            pose = advance(pose, velocity)
        delta = pose-actual
        metrics[label] = dict(xy_rmse_m=delta[:,:2].square().sum(-1).mean().sqrt().item(),
            yaw_rmse_rad=torch.atan2(delta[:,2].sin(),delta[:,2].cos()).square().mean().sqrt().item())
    return metrics


def joined(groups, device):
    states = tuple(torch.cat(items).to(device) for items in zip(*(g["states"] for g in groups),strict=True))
    batch = {k:torch.cat([g[k] for g in groups]).to(device) for k in ("features","held","refresh","pose","action")}
    batch["previous_velocity"] = torch.cat([F.pad(g["velocity"],(0,0,1,0)) for g in groups]).to(device)
    offset, starts = 0, []
    for g in groups:
        starts.append(indices(g)+offset)
        offset += len(g["pose"])
    return batch, states, starts


def batches(starts, count, seed):
    rng = torch.Generator().manual_seed(seed)
    return [torch.cat([choices[torch.randint(len(choices),(BATCH//len(starts),),generator=rng)]
                      for choices in starts]) for _ in range(count)]


def objective(student, batch, states, start, plant, method):
    state = tuple(s[start] for s in states)
    pos = batch["pose"][start]
    ref = pos
    vel = batch["previous_velocity"][start]
    ref_vel = vel
    motor_loss, pose_loss = 0., 0.
    for t in range(HORIZON):
        j = start+t
        f, refresh = batch["features"][j], batch["refresh"][j]
        sides, _ = student.combined_sides(f)
        held = torch.where(refresh.bool(), batch["held"][j], student.retained_intent(state[3], sides))
        mean, _, state, neural = student.dynamics(f, state, with_value=False, intent=held, refresh=refresh)
        action = student.motor_command(mean, neural)
        demonstration = batch["action"][j]
        motor_loss = motor_loss + (action-demonstration).square().mean()
        if method == "imagined":
            vel = plant_terms(vel,action) @ plant
            ref_vel = plant_terms(ref_vel,demonstration) @ plant
            pos, ref = advance(pos,vel), advance(ref,ref_vel)
            # Equal units come from the elapsed time and the body's learned half-length.
            delta = (pos-ref)/(.1*(t+1))
            length = F.softplus(student.raw_body_extent)[0]
            pose_loss = pose_loss + (delta[:,:2].square().sum(-1)+(length*delta[:,2]).square()).mean()
    return (motor_loss+pose_loss)/HORIZON


def sync(device):
    if device=="cuda":
        torch.cuda.synchronize()


def setup(groups, plant, device):
    student = make_student().to(device)
    batch, states, starts = joined(groups,device)
    optimizer = torch.optim.Adam([student.retention_slope, student.retention_bias],lr=.06)
    return student,batch,states,starts,plant.to(device),optimizer


def update(context, ids, method):
    student,batch,states,_,plant,optimizer = context
    optimizer.zero_grad()
    loss = objective(student,batch,states,ids,plant,method)
    loss.backward()
    optimizer.step()
    return loss.detach()


def train(folder):
    torch.set_num_threads(1)
    if not DATA.exists():
        collect()
    groups = prepare()
    training = [g for g in groups if not g["key"].endswith("_val")]
    validation = [g for g in groups if g["key"].endswith("_val")]
    plant = fit_body(groups)
    metrics = {g["key"]:body_errors(g,plant) for g in validation}
    devices = ["cpu"]+(["cuda"] if torch.cuda.is_available() else [])
    bench = {}
    fits = {}
    for method in ("direct", "imagined"):
        bench[method] = {}
        for device in devices:
            ctx = setup(training,plant,device)
            ids = [i.to(device) for i in batches(ctx[3],8,351)]
            for i in ids[:3]:
                update(ctx,i,method)
            sync(device)
            then = perf_counter()
            for i in ids[3:]:
                update(ctx,i,method)
            sync(device)
            bench[method][device] = (perf_counter()-then)/len(ids[3:])
        device = min(bench[method], key=bench[method].get)
        ctx = setup(training,plant,device)
        ids = [i.to(device) for i in batches(ctx[3],UPDATES,352)]
        then = perf_counter()
        losses = [float(update(ctx,i,method)) for i in ids]
        sync(device)
        elapsed = perf_counter()-then
        student = ctx[0]
        with torch.no_grad():
            batch,states,starts = joined(validation,device)
            checks = [j.to(device) for j in batches(starts,5,353)]
            scores = {k:float(torch.stack([objective(student,batch,states,j,plant.to(device),k)
                                          for j in checks]).mean()) for k in ("direct","imagined")}
        info = dict(method=method, device=device, elapsed_s=elapsed, updates=UPDATES, horizon=HORIZON,
            batch=BATCH, train_keys=[g["key"] for g in training], holdout_losses=scores,
            train_loss_first=losses[0],train_loss_last=losses[-1], slope=student.retention_slope.item(),
            bias=student.retention_bias.item(), parent=BASE.as_posix())
        fits[method] = info
        save_student(folder/(method+".pt"),student.to("cpu"),info)
    save_json(folder/"fit.json",dict(bench_s_per_update=bench, fits=fits, validation=metrics,
        device_names=dict(cpu="local CPU, one intra-op thread",cuda=torch.cuda.get_device_name() if "cuda" in devices else None),
        plant_coefficients=plant.tolist(), model_fit_transitions=sum(len(g["velocity"])-2 for g in training),
        demos={g["key"]:dict(decisions=len(g["action"]),max_command_replay_error=g["replay_error"]) for g in groups},
        method="8-step body-response and recurrent-policy differentiation on replayed observations and renewal events; "
               "teacher path and candidate path use the same fitted body model. No regenerated perception or critic."))
