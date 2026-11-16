"""Focused development probe: persistent intention versus independent motors.

Reports behavior and outcomes separately. All worlds are synthetic development
conditions, and this probe performs no parameter updates or weight selection.
"""
import argparse
import json
import math
from pathlib import Path
from common.go2.response import load_response
import time
import numpy as np
import torch
from common.experiment import save_json
from common.go2.geometry import FOOTPRINT
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.fly_navigation import FlyNavigationNetwork,FlyIntentNetwork
from channel_competition.spatial_training import collect,training_world,random_streams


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
    calibration=load_response()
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
    calibration=load_response()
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


def focused_metrics(data,world):
    """Outcomes stop at the first failure; driver summaries exclude that step."""
    trace=data['diagnostics'];rows=[]
    for j in range(len(world['pose'])):
        active=data['valid'][:,j];safe=active&~trace['failed'][:,j]
        failed=torch.where(active&trace['failed'][:,j])[0]
        final=int(torch.where(active)[0][-1])
        initial_extent=world['pose'][j,2].cos().abs()*FOOTPRINT[0]+world['pose'][j,2].sin().abs()*FOOTPRINT[1]
        initially_past=bool(world['pose'][j,0]-initial_extent>world['actors'][j,0,0]+world['actors'][j,0,8]+.05)
        passed=bool(trace['passed'][final,j,0]) and bool(world['barrier_count'][j]) and not initially_past
        arrived=bool(trace['true_arrival'][final,j]&trace['reported'][final,j]&~trace['failed'][final,j])
        distance=(trace['pose'][:,j,:2]-world['goal'][j,:2]).norm(dim=-1)
        row=dict(task=world['subtask_names'][int(world['subtask'][j])],episode=j,
            safe_completed=arrived,new_safe_passage=passed,passed_without_completion=passed and not arrived,
            safety_failure=bool(len(failed)),first_safety_failure_s=float((failed[0]+1)*.1) if len(failed) else None,
            true_arrival=bool(trace['true_arrival'][final,j]),observed_completion=bool(trace['reported'][final,j]),
            final_distance_m=float(distance[final]),closest_distance_before_failure_m=float(distance[safe].min()) if safe.any() else None)
        # These are pathway associations, not causal effects of deleting them.
        if 'intent_projection' in trace:
            z=data['intent'][:,j,0]
            near=safe&(trace['pre_pose'][:,j,0]>1.)&(trace['pre_pose'][:,j,0]<3.)
            if near.any():
                pathway={}
                for key in ('goal_projection','obstacle_projection','intent_projection'):
                    difference=trace[key][:,j,:,0]-trace[key][:,j,:,1]
                    pathway[key+'_along_intent']=(difference*z.sign()[:,None])[near].mean(0).tolist()
                pathway['command_mean']=trace['command'][:,j][near].mean(0).tolist()
                pathway['minimum_clearance_m']=float(trace['clearance'][:,j][near].min())
                row['safe_approach_pathways']=pathway
        rows.append(row)
    summary={}
    for name in world['subtask_names']:
        selected=[r for r in rows if r['task']==name]
        summary[name]=dict(count=len(selected),**{key:sum(r[key] for r in selected) for key in
            ('safe_completed','new_safe_passage','passed_without_completion','safety_failure','true_arrival','observed_completion')})
    return dict(subtasks=summary,episodes=rows,active_proxy_transitions=int(data['valid'].sum()))


def focused_probe(folder,checkpoint,seed=90501,repeats=8,steps=384,pathway_study=False,response_calibration=None,
                  sampling_modes=('deployment','intent_only','joint')):
    """Requested sampling modes on fixed arrival / bypass / rejoin tasks."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    calibration_path=Path(response_calibration) if response_calibration else Path(__file__).with_name('models')/'response.json'
    calibration=load_response(calibration_path)
    world=training_world(6*repeats,'cpu',torch.Generator().manual_seed(seed),'single_fixed',calibration)
    # Hold the plant at its published fitted coefficients in this comparison.
    world['body_response'][:]=torch.tensor(calibration['body_response'])
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    renewal_deployment=payload.get('architecture') in ('fly_circuit_v5','fly_circuit_v6','fly_circuit_v7','fly_circuit_v8','fly_circuit_v9')
    choices={'deployment':(renewal_deployment,False),'conditional_mean':(False,False),
             'intent_only':(True,False),'motor_only':(False,True),'joint':(True,True)}
    variants=tuple((name,*choices[name]) for name in sampling_modes)
    if pathway_study:variants=tuple((name,True,False) for name in ('goal_quarter','intent_double','advance_half'))
    records={};baseline_noise=None;matched=True;started=time.perf_counter()
    for name,intention,motor in variants:
        model=model_from_checkpoint(payload).eval()
        if pathway_study:
            with torch.no_grad():
                intent_gain=model.raw_local_choice if renewal_deployment else model.raw_intent_gain
                parameter,factor={'goal_quarter':(model.raw_goal_drive,.25),
                                  'intent_double':(intent_gain,2.),
                                  'advance_half':(model.raw_advance,.5)}[name]
                parameter.copy_(torch.log(torch.expm1(torch.nn.functional.softplus(parameter)*factor)))
                if name=='advance_half':model.travel_readout.weight.mul_(.5)
        data,_=collect(model,world,steps,torch.Generator().manual_seed(seed+1),diagnostics=True,
            intent_exploration='renewal',streams=random_streams(seed+2),
            intent_stochastic=intention,motor_stochastic=motor)
        noise=data['diagnostics']['sensor_innovations']
        if baseline_noise is None:baseline_noise=noise.clone()
        else:matched=matched and torch.equal(baseline_noise,noise)
        records[name]=focused_metrics(data,world)
        arrays={key:value.numpy() for key,value in data['diagnostics'].items()}
        arrays.update({k:data[k].numpy() for k in ('ego','objects','intent','valid','reward')})
        if 'refresh' in data:arrays['refresh']=data['refresh'].numpy()
        arrays.update({f'state_{i}':v.numpy() for i,v in enumerate(data['states'])})
        arrays.update({key:world[key].numpy() for key in ('pose','goal','actors','limits','subtask')})
        # Initial pose and per-step pose are distinct, including in saved files.
        arrays['start']=world['pose'].numpy();arrays['pose']=data['diagnostics']['pose'].numpy()
        np.savez_compressed(folder/f'{name}.npz',**arrays)
        save_json(folder/'comparison.json',records)
        print(name,json.dumps(records[name]['subtasks']),flush=True)
    save_json(folder/'protocol.json',dict(checkpoint=str(checkpoint),seed=seed,repeats_per_task=repeats,steps=steps,
        random_streams=dict(world=seed,environment=seed+2,intention=seed+100005,motor=seed+200005),
        identical_environment_innovations=matched,
        comparison='Identical random innovations, not identical observations: trajectories and visibility can differ',
        body_response='Published coefficients fixed across all conditions; no coefficient randomization',
        response_calibration=str(calibration_path),
        scope='Fixed development tasks and mirrors; free rejoin starts are not full bypass successes',
        pathway_study=pathway_study,
        sampling_modes=[name for name,_,_ in variants],
        deployment_intent='hold/reselect' if renewal_deployment else 'conditional mean',
        intervention='If enabled: one inherited-weight gain modification at a time; intent only, same seed/shape as focused baseline. No retraining; no online intervention or route' if pathway_study else None,
        attribution='Pathway summaries strictly before first safety failure; nonlinear associations alone are not causal attribution',
        new_optimizer_steps=0,proxy_transitions=len(variants)*len(world['pose'])*steps,
        active_proxy_transitions=sum(r['active_proxy_transitions'] for r in records.values()),
        wall_seconds=time.perf_counter()-started,physical_episodes=0,currency_cost=None))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--seed',type=int,default=90201)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--steps',type=int,default=384)
    parser.add_argument('--exploration-study',action='store_true',help='Fixed 32-case initial intention duration/gain contrasts; no training')
    parser.add_argument('--focused',action='store_true',help='Three sampling modes, fixed single-obstacle curriculum, separated random streams')
    parser.add_argument('--sampling-modes',nargs='+',choices=('deployment','conditional_mean','intent_only','motor_only','joint'),
        default=('deployment','intent_only','joint'),help='Focused modes; motor_only is an optional additional control')
    parser.add_argument('--pathway-study',action='store_true',help='Three separate goal / intention / advance gain diagnostics; no learning')
    parser.add_argument('--repeats',type=int,default=8)
    parser.add_argument('--response-calibration',type=Path)
    parser.add_argument('--intent-exploration',choices=('gaussian','renewal'),default='gaussian')
    args=parser.parse_args()
    if (args.focused or args.pathway_study) and args.checkpoint is None:
        parser.error('--focused and --pathway-study require an intention-network --checkpoint')
    if args.focused or args.pathway_study:focused_probe(args.output,args.checkpoint,args.seed,args.repeats,args.steps,args.pathway_study,args.response_calibration,args.sampling_modes)
    elif args.exploration_study:exploration_study(args.output,args.seed,args.steps,args.intent_exploration)
    else:probe(args.output,args.checkpoint,args.seed,args.batch,args.steps,args.intent_exploration)


if __name__=='__main__':main()
