"""Focused development probe: persistent intention versus independent motors.

Reports behavior and outcomes separately. All worlds are synthetic development
conditions, and this probe performs no parameter updates or weight selection.
"""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from common.experiment import save_json
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.fly_navigation import FlyNavigationNetwork,FlyIntentNetwork
from channel_competition.spatial_training import collect,training_world


def behavior(data,selected):
    valid=data['valid'][:,selected];pair=valid[1:]&valid[:-1]
    trace=data['diagnostics'];command=trace['command'][:,selected]
    yaw=command[:,:,1]
    flips=((yaw[1:]*yaw[:-1]<0)&pair).sum()
    result=dict(mean_command_change=(command[1:]-command[:-1]).abs()[pair].mean(0).tolist(),
        yaw_sign_run_s=float(.1*valid.sum()/(flips+len(selected))),
        forward_command_fraction=float((command[:,:,0][valid]>.04).float().mean()),
        reverse_command_fraction=float((command[:,:,0][valid]<-.04).float().mean()),
        pause_command_fraction=float((command[:,:,0][valid].abs()<=.04).float().mean()),
        mean_episode_return=float(data['reward'][:,selected].sum(0).mean()))
    for key in ('travel_drive','directional_brake','locomotor_populations','intent_update'):
        if key in trace:result['mean_'+key]=trace[key][:,selected][valid].mean(0).tolist()
    for key in ('transient','sustained'):
        if key in trace:
            state=trace[key][:,selected]
            result['mean_absolute_'+key+'_side_difference']=float((state[:,:,0]-state[:,:,1]).mean(-1).abs()[valid].mean())
    if 'intent' in data:
        z=data['intent'][:,selected,0]
        flips=((z[1:]*z[:-1]<0)&pair).sum()
        result['intent_sign_run_s']=float(.1*valid.sum()/(flips+len(selected)))
        x,y=z[:-1][pair],z[1:][pair]
        scale=x.std(unbiased=False)*y.std(unbiased=False)
        # A constant deterministic intention has no defined correlation.
        result['intent_lag1_correlation']=float(((x-x.mean())*(y-y.mean())).mean()/scale) if scale>0 else None
    if 'refresh' in data:
        result['intent_refresh_fraction']=float(data['refresh'][:,selected,0][valid].mean())
    return result


def probe(folder,checkpoint=None,seed=90201,batch=128,steps=384,intent_exploration='gaussian'):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    calibration=json.loads(Path(__file__).with_name('models').joinpath('response.json').read_text(encoding='utf-8'))
    variants=[('v2_stochastic',FlyNavigationNetwork,True),('v3_stochastic',FlyIntentNetwork,True),
              ('v2_deterministic',FlyNavigationNetwork,False),('v3_deterministic',FlyIntentNetwork,False)]
    if checkpoint:variants=[('trained_deterministic',None,False),('trained_stochastic',None,True)]
    records={};started=time.perf_counter()
    for name,network,stochastic in variants:
        torch.manual_seed(89101)
        model=(model_from_checkpoint(torch.load(checkpoint,map_location='cpu',weights_only=True)) if checkpoint else network()).eval()
        if not checkpoint and isinstance(model,FlyIntentNetwork):
            # Preserve the first pilot's initial comparison as defaults evolve.
            with torch.no_grad():model.intent_timescale.bias.fill_(math.log(.85))
        world=training_world(batch,'cpu',torch.Generator().manual_seed(seed),'fly',calibration)
        data,metrics=collect(model,world,steps,torch.Generator().manual_seed(seed+1),stochastic=stochastic,diagnostics=True,intent_exploration=intent_exploration)
        metrics['behavior']={}
        for i,task in enumerate(world['subtask_names']):
            ids=torch.where(world['subtask']==i)[0]
            if len(ids):metrics['behavior'][task]=behavior(data,ids)
        metrics['decision_bias_mean']=float(model.decision_bias.detach().mean())
        metrics['motor_std']=model.log_std.detach().exp().tolist()
        if isinstance(model,FlyIntentNetwork):
            metrics['intent_stationary_std']=float(model.intent_log_std.detach().exp())
            metrics['intent_target_weight_norm']=float(model.intent_target.weight.detach().norm())
            metrics['intent_timescale_weight_norm']=float(model.intent_timescale.weight.detach().norm())
        records[name]=metrics
        arrays={key:value.cpu().numpy() for key,value in data['diagnostics'].items()}
        arrays.update(valid=data['valid'].numpy(),reward=data['reward'].numpy(),subtask=world['subtask'].numpy(),
                      start=world['pose'].numpy(),goal=world['goal'].numpy(),actors=world['actors'].numpy())
        if 'intent' in data:arrays['intent']=data['intent'].numpy()
        if 'refresh' in data:arrays['refresh']=data['refresh'].numpy()
        np.savez_compressed(folder/f'{name}.npz',**arrays)
        save_json(folder/'probe.json',records)
        print(name,{k:round(v['proxy_arrival_fraction'],3) for k,v in metrics['subtasks'].items()},flush=True)
    save_json(folder/'protocol.json',dict(seed=seed,batch=batch,steps=steps,checkpoint=str(checkpoint) if checkpoint else None,
        intent_exploration=intent_exploration,
        initial_intention_tau_s=1. if checkpoint is None else None,
        scope='Synthetic development; matched world seeds, not an independent benchmark or architecture attribution',
        sign_run='Total active time / (adjacent sign reversals + episode count), no yaw deadband',
        command_threshold_mps=.04,new_optimizer_steps=0,proxy_transitions=len(variants)*batch*steps,
        active_proxy_transitions=sum(m['active_proxy_transitions'] for m in records.values()),
        wall_seconds=time.perf_counter()-started,physical_episodes=0,currency_cost=None))
    return records


def exploration_study(folder,seed=90221,steps=384,intent_exploration='gaussian'):
    """Two initialization contrasts on 32 matched near-symmetric obstacles."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    calibration=json.loads(Path(__file__).with_name('models').joinpath('response.json').read_text(encoding='utf-8'))
    source=training_world(256,'cpu',torch.Generator().manual_seed(seed),'fly',calibration)
    selected=source['subtask']==3
    world={k:v[selected].clone() if isinstance(v,torch.Tensor) else v for k,v in source.items()}
    records={};started=time.perf_counter()
    for name,tau,gain in (('initial',1.,1.),('longer_intention',1.8,1.),('stronger_intention',1.,2.)):
        torch.manual_seed(89101);model=FlyIntentNetwork().eval()
        with torch.no_grad():
            model.intent_timescale.bias.fill_(math.log((tau-.15)/(2.-tau)))
            model.raw_intent_gain.fill_(math.log(math.expm1(gain)))
        data,metrics=collect(model,world,steps,torch.Generator().manual_seed(seed+1),diagnostics=True,intent_exploration=intent_exploration)
        metrics['behavior']=behavior(data,torch.arange(32))
        metrics.update(initial_intention_tau_s=tau,initial_intention_gain=gain)
        records[name]=metrics
        arrays={k:v.numpy() for k,v in data['diagnostics'].items()}
        if 'refresh' in data:arrays['refresh']=data['refresh'].numpy()
        np.savez_compressed(folder/f'{name}.npz',**arrays,
                            intent=data['intent'].numpy(),valid=data['valid'].numpy(),actors=world['actors'].numpy())
        save_json(folder/'study.json',records)
        print(name,metrics['subtasks']['single_obstacle'],flush=True)
    save_json(folder/'protocol.json',dict(seed=seed,batch=32,steps=steps,new_optimizer_steps=0,
        intent_exploration=intent_exploration,
        proxy_transitions=3*32*steps,active_proxy_transitions=sum(m['active_proxy_transitions'] for m in records.values()),
        wall_seconds=time.perf_counter()-started,physical_episodes=0,currency_cost=None,
        scope='Fixed untrained network, two separate initialization changes; sampled exploration only, not learned navigation'))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--seed',type=int,default=90201)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--steps',type=int,default=384)
    parser.add_argument('--exploration-study',action='store_true',help='Fixed 32-case initial intention duration/gain contrasts; no training')
    parser.add_argument('--intent-exploration',choices=('gaussian','renewal'),default='gaussian')
    args=parser.parse_args()
    if args.exploration_study:exploration_study(args.output,args.seed,args.steps,args.intent_exploration)
    else:probe(args.output,args.checkpoint,args.seed,args.batch,args.steps,args.intent_exploration)


if __name__=='__main__':main()
