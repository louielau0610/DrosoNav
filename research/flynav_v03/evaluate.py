"""Paired independent closed-loop tests, actual frame timing and saved trajectories."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from research.flynav_v03.features import ROOT, Frontend, stack_records
from research.flynav_v03.model import FlyNav
from research.flynav_v03.world import World, make_scene
from research.flynav_v03.experiment import tensors, save_json
from research.flynav_v01.collision_test import save_csv


def load_network(out,name,seed,suffix):
    saved=torch.load(out/'models'/f'{name}_{seed}_{suffix}.pt',weights_only=False)
    net=FlyNav(saved['model'],lc4_mode=saved['config']['lc4_mode'],hidden=saved['config']['hidden'],
               sparse_bound=saved['config']['sparse_bound'])
    net.load_state_dict(saved['state']);net.eval()
    return net,saved


def episode(scene,cfg,condition,net=None,risknet=None,threshold=float('inf')):
    world=World(scene,cfg,condition);front=Frontend();history=[];risk_history=[]
    trajectory=[];latency=[];unknown=0;alarm_times=[];unsafe_times=[];speed=[];coverages=[]
    started=perf_counter();last_alarm=None;response=None;counterfactual_false_alarm=False
    for step in range(cfg['policy_steps']):
        image,mask=world.render();begin=perf_counter()
        observation=front.step(image,cfg['dt'],mask)
        if observation is not None:coverages.append(float(observation['valid'].mean()))
        prob=None;available=False
        if observation is None:
            action=7 if net is not None else world.teacher()
        elif net is None:
            action=world.teacher()
        else:
            observation['context']=world.context()
            if len(history)==16:history=[]
            history.append(observation);risk_history.append(observation)
            risk_history=risk_history[-24:]
            sparse=net.lc4.mode=='LC4_sparse_tune'
            x=tensors({k:v[None] for k,v in stack_records(history).items() if k!='z' or sparse})
            xr=tensors({k:v[None] for k,v in stack_records(risk_history).items() if k!='z' or sparse})
            with torch.no_grad():
                result=net(x);action=int(result['action'][0,-1].argmax())
                prob=float(risknet(xr)['risk'][0,-1].sigmoid())
            available=any(r['valid'].sum()>0 for r in risk_history)
            if not available:unknown+=1;prob=None
        elapsed=(perf_counter()-begin)*1000;latency.append(elapsed)
        ttc,_=world.collision_horizon(cfg['risk_horizon'])
        unsafe=np.isfinite(ttc)
        if unsafe:unsafe_times.append(world.time)
        alarm=available and prob is not None and prob>=threshold
        if alarm:
            alarm_times.append(world.time)
            if not unsafe:counterfactual_false_alarm=True
            if last_alarm is None:last_alarm=world.time
        result=world.step(action)
        if last_alarm is not None and response is None and (abs(world.motion[1])>.2 or world.motion[0]<.2):
            response=world.time-last_alarm
        speed.append(world.motion[0])
        trajectory.append(dict(t=world.time,x=world.position[0],y=world.position[1],heading=world.heading,
            action=action,requested_v=result['requested'][0],requested_w=result['requested'][1],
            executed_v=result['executed'][0],executed_w=result['executed'][1],measured_v=world.motion[0],
            measured_w=world.motion[1],risk=prob,available=available,alarm=alarm,
            horizon_collision=bool(unsafe),contact=result['collision'],intervention=False,latency_ms=elapsed))
        if result['success'] or result['collision']:break
    lead=None
    if result['collision']:
        warnings=[t for t in alarm_times if 0<world.time-t<=2]
        if warnings:lead=world.time-min(warnings)
    efficiency=world.initial_distance/max(world.path,world.initial_distance) if result['success'] else 0.
    return dict(collision=int(result['collision']),success=int(result['success']),
        timeout=int(not result['collision'] and not result['success']),collisions=int(result['collision']),
        path_m=world.path,path_efficiency_lower_bound=float(efficiency),duration_s=world.time,
        stationary_s=float(np.sum(np.abs(speed)<.05)*cfg['dt']),mean_speed=float(np.mean(speed)),
        warning_lead_s=lead,response_after_warning_s=response,any_alarm=int(bool(alarm_times)),
        counterfactual_horizon_false_alarm=int(counterfactual_false_alarm),
        unknown_fraction=unknown/max(len(trajectory)-1,1),intervention_fraction=0.,
        flow_coverage=float(np.mean(coverages)) if coverages else 0.,
        current_unknown_fraction=float(np.mean(np.array(coverages)==0)) if coverages else 1.,
        latency_p50_ms=float(np.median(latency[1:])),latency_p95_ms=float(np.quantile(latency[1:],.95)),
        wall_seconds=perf_counter()-started),trajectory


def run(out,quarter=False,smoke=False):
    cfg=json.loads((out/'config.json').read_text());torch.set_num_threads(1)
    names=[n for n in cfg['models'] if n!='MASK-only']
    if quarter:names=['BioTrainable','BioScrambled','UnstructuredSmall']
    suffix='policy_quarter' if quarter else 'policy'
    folder=out/('closed_loop_quarter' if quarter else 'closed_loop')
    folder.mkdir(exist_ok=False);(folder/'trajectories').mkdir()
    scenes=[make_scene(cfg['scene_seed']+20000+i,cfg) for i in range(cfg['policy_test_episodes'])]
    save_json(folder/'scenes.json',scenes)
    all_rows=[]
    candidates=[(n,s) for n in names for s in cfg['training_seeds']]
    if not quarter:candidates=[('Oracle',0)]+candidates
    for name,seed in candidates:
        net=risknet=None;threshold=float('inf')
        if name!='Oracle':
            net,saved=load_network(out,name,seed,suffix)
            risknet,risk_saved=load_network(out,name,seed,'risk');threshold=risk_saved['threshold']
            # LEARNED_spatial: policy adapter risk head is separately identified;
            # original 183-parameter offline risk predictor is not relabelled here.
            if name=='LEARNED_spatial':threshold=.5
        conditions=['clean'] if quarter or smoke else ['clean']+cfg['ood']
        for condition in conditions:
            selected=scenes if condition=='clean' else scenes[:min(6,len(scenes))]
            for scene in selected:
                result,trajectory=episode(scene,cfg,condition,net,risknet,threshold)
                row=dict(model=name,seed=seed,condition=condition,scene=scene['seed'],**result)
                all_rows.append(row)
                save_json(folder/'trajectories'/f'{name}_{seed}_{condition}_{scene["seed"]}.json',trajectory)
            subset=all_rows[-len(selected):]
            print(f'closed {name} seed={seed} {condition}: success={np.mean([r["success"] for r in subset]):.3f}, collision={np.mean([r["collision"] for r in subset]):.3f}',flush=True)
            save_csv(folder/'episodes.csv',all_rows)
    return all_rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--quarter',action='store_true')
    p.add_argument('--smoke',action='store_true');a=p.parse_args();run(ROOT/a.out,a.quarter,a.smoke)
