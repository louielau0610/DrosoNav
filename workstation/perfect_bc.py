"""Seed-matched expert rollouts and 32-step recurrent imitation on planar training worlds."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from channel_competition.flynav_core import load_core
from channel_competition.paper_proxy import REWARD_V2, advance, initial_plant, pack_worlds, sense
from channel_competition.paper_worlds import TRAIN_LAYOUT_BASE, curriculum_batch
from channel_competition.train_e2e import BC_BASES, Window, new_model, reset_episode, rollout_noise, select
from workstation.perfect_common import MODELS, ROOT, write

STEPS, LANES, WINDOW = 256, 64, 32
OUT = ROOT / "trained_models"
DATA = ROOT / "bc"


def save_pt(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".pending")
    torch.save(payload, staged)
    staged.replace(path)


def save_initial(name, seed, model, training):
    payload = dict(architecture=model.architecture, parameters=asdict(model.p), round_index=0,
                   model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                   training=dict(method=name, seed=seed, profile="v2", environment_steps=0, optimizer_steps=0,
                                 comparison_group="supplementary_controlled_comparisons", **training))
    if hasattr(model,"config"):
        payload["config"]=asdict(model.config)
    save_pt(OUT / f"{name}_s{seed}.pt", payload)


def shard_path(seed, stage, index):
    return DATA / f"seed_{seed}" / f"stage_{stage}_split_{index}.pt"


@torch.no_grad()
def demos(seed):
    teacher, _ = load_core(MODELS / f"flynav_core_v2_s{seed}.pt")
    teacher.cuda()
    # Partition by entire independently generated worlds before collection.
    # Index 3 of each stage is always reserved for validation.
    for stage in range(5):
        for split in range(4):
            path = shard_path(seed, stage, split)
            if path.is_file():
                continue
            layout_index = 20000 + split
            cases, rng = curriculum_batch(seed,stage,layout_index,LANES,v2=True)
            world = pack_worlds(cases,rng,STEPS,"cuda",randomized=True, route_axis=True, action_delay_max=1,
                                potential_horizon_m=3., timeout_penalty=12., time_cost=REWARD_V2["time"],
                                clearance_gain=REWARD_V2["clearance"], clearance_margin=REWARD_V2["clearance_margin"],
                                failure_penalty=REWARD_V2["failure"], velocity_lag_max=REWARD_V2["velocity_lag_max"])
            sensor, noise = rollout_noise(STEPS,LANES,"cuda",8_000_000 + seed*200 + stage*4+split)
            initial = plant = initial_plant(world)
            init_state = state = teacher.initial(LANES,"cuda")
            rows = []
            for t in range(STEPS):
                ego, objects, tracks, age = sense(world, plant, sensor[t])
                latent, _, state, _ = teacher.policy(ego,objects,state,with_value=False,
                                             body_extent=world.extent,intent_noise=noise[t,:,:1])
                action = teacher.decode(latent)
                plant, reward, done, *_ = advance(world,plant,action,tracks,age)
                rows.append((ego,objects,action,done,reward))
                plant,state=reset_episode(plant,state,done,initial,init_state)
            ego,objects,cmd,done,reward=[torch.stack(x).cpu() for x in zip(*rows)]
            returns=reward.clone()
            for t in range(STEPS-2,-1,-1):
                returns[t]+= .99*(~done[t])*returns[t+1]
            save_pt(path,dict(ego=ego,objects=objects,action=cmd,done=done,returns=returns,extent=world.extent.cpu(),
                              train_layout_base=TRAIN_LAYOUT_BASE,seed=seed,stage=stage,round_index=layout_index,
                              split="validation" if split==3 else "train"))
            print("Expert shard",path,flush=True)


def pretrain(base, seed):
    name = f"{base}_bc_only"
    if (OUT/f"{name}_s{seed}.pt").exists():
        return
    torch.manual_seed(seed)
    model = new_model(base).cuda()
    with torch.no_grad():
        model.log_std.fill_(-1.5)
    opt = torch.optim.Adam(model.parameters(),lr=3e-4,fused=True)
    initial = model.initial(LANES,"cuda")
    def loss_window(state,ego,obj,cmd,extent,done,returns):
        commands,values=[],[]
        for t in range(WINDOW):
            latent,v,state,_=model.policy(ego[t],obj[t],state,body_extent=extent)
            commands.append(model.decode(latent))
            values.append(v)
            state=tuple(select(a,done[t],b) for a,b in zip(state,initial))
        mse=F.mse_loss(torch.stack(commands),cmd)
        critic=F.smooth_l1_loss(torch.stack(values),returns,beta=2.)
        return state,mse.detach(),critic.detach(),mse+.25*critic
    train=Window(loss_window,opt,model,capture=True)
    validate=Window(torch.no_grad()(loss_window),capture=True)
    folder=DATA/name/f"seed_{seed}"
    latest=folder/"latest.pt"
    curve=[]
    best=float("inf")
    best_epoch=0
    if latest.exists():
        saved=torch.load(latest,map_location="cuda",weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        curve,best,best_epoch=saved["curve"],saved["best"],saved["best_epoch"]
    def epoch_loss(shards,runner):
        stats=[]
        for f in shards:
            d=torch.load(f,map_location="cuda",weights_only=True)
            state=tuple(t.clone() for t in initial)
            for start in range(0,STEPS,WINDOW):
                sl=slice(start,start+WINDOW)
                state,mse,critic,_=runner(state,d["ego"][sl],d["objects"][sl],d["action"][sl],d["extent"],
                                          d["done"][sl],d["returns"][sl])
                stats.append(torch.stack((mse,critic)).clone())
        return torch.stack(stats).mean(0).tolist()
    training=[shard_path(seed,i,j) for i in range(5) for j in range(3)]
    validation=[shard_path(seed,i,3) for i in range(5)]
    for epoch in range(len(curve)+1, 21):
        if len(curve)-best_epoch>=3:
            break
        rng=np.random.default_rng([seed,epoch])
        train_metrics=epoch_loss([training[i] for i in rng.permutation(len(training))],train)
        val_metrics=epoch_loss(validation,validate)
        if not np.isfinite([*train_metrics,*val_metrics]).all():
            raise FloatingPointError(f"{name}/{seed} BC loss at epoch {epoch}")
        curve.append(dict(epoch=epoch,train_action_mse=train_metrics[0],train_value_huber=train_metrics[1],
                          validation_action_mse=val_metrics[0],validation_value_huber=val_metrics[1]))
        if val_metrics[0]<best:
            best,best_epoch=val_metrics[0],epoch
            save_pt(folder/f"best_epoch_{epoch:02d}.pt",model.state_dict())
        save_pt(latest,dict(model=model.state_dict(),optimizer=opt.state_dict(),curve=curve,best=best,best_epoch=best_epoch))
        write(folder/"curve.json",curve)
        print(name,seed,curve[-1],flush=True)
    best_state=torch.load(folder/f"best_epoch_{best_epoch:02d}.pt",weights_only=True)
    model.load_state_dict(best_state)
    save_pt(folder/"best.pt",best_state)
    write(folder/"curve.json",curve)
    save_initial(name,seed,model,dict(expert=f"flynav_core_v2_s{seed}", demonstrations=245760,
                 planar_validation_transitions=81920,validation_best_epoch=best_epoch,
                 bc_epochs=len(curve),bc_updates=len(curve)*120, sequence_steps=32,log_std=-1.5,
                 critic_warmup="Discounted expert returns with terminal and finite rollout boundaries",
                 curve=str(folder/"curve.json")))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=("demos",*BC_BASES))
    parser.add_argument("seed",type=int)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.method=="demos":
        demos(args.seed)
    else:
        pretrain(args.method,args.seed)
