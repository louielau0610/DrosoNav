"""Non-gradient online prototype and frozen evaluation; formal execution is delegated."""
import argparse
import csv
import json
import shutil
from pathlib import Path
from time import perf_counter
import numpy as np
from research.flynav_v03.features import ROOT,Frontend
from research.flynav_v03.world import World,make_scene
from research.flynav_v03.dopamine import DopamineMemory,observation_vector

MODULE=Path(__file__).resolve().parent


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item()),encoding='utf-8')


def rollout(memory,scene,world_config,plastic=False,explore=False,condition='clean',capture=False,vectorizer=None):
    env=World(scene,world_config,condition);front=Frontend();memory.reset_episode()
    log=[];pre=[];post=[];dan=[];changed=0.;began=perf_counter();speed=[]
    pending_details=None;pending_action=None
    vectors=[];alternatives=[];actions=[];times=[];coverages=[]
    for step in range(world_config['policy_steps']):
        frame,mask=env.render();start=perf_counter();rec=front.step(frame,world_config['dt'],mask)
        if rec is None:
            action=7;details=None
        else:
            vector=(observation_vector if vectorizer is None else vectorizer)(rec,env.context())
            action,details=memory.decide(vector,explore=explore)
            coverages.append(float(rec['valid'].mean()))
            if capture:
                vectors.append(vector);actions.append(action);times.append(env.time)
                scrambled=np.concatenate([rec['scrambled_cells'][:71]@front.data['L'].bio,
                                          rec['scrambled_cells'][71:]@front.data['R'].bio])
                moment=[]
                for side,cells in [('L',rec['cells'][:71]),('R',rec['cells'][71:])]:
                    moment.extend([cells.mean(),float(cells@front.data[side].cell_q)/(float(cells.sum())+1e-6)])
                variants=[]
                for raw in [scrambled,np.array(moment)]:
                    alt=vector.copy();alt[:4]=raw/(1+np.abs(raw));variants.append(alt)
                alternatives.append(variants)
        # Credit the command being executed after the one-step actuator delay,
        # using the observation under which that command was selected.
        executed_details=pending_details
        credit_action=pending_action
        if executed_details is not None:
            memory.trace(executed_details['kc'],executed_details['mbon'],world_config['dt'])
        pending_details=details;pending_action=action
        # Earlier pending pulses are delivered at this tick before a new outcome.
        pulse,change=memory.deliver(world_config['dt'],plastic=plastic);changed+=change
        latency=(perf_counter()-start)*1000
        event=env.step(action)
        # Only observed contact supplies aversive feedback; geometry never selects a student action.
        if plastic:memory.event(event['collision'])
        if executed_details is not None:
            pre.append(executed_details['kc']);post.append(executed_details['mbon']);dan.append(pulse)
        speed.append(env.motion[0])
        log.append(dict(step=step,x=float(env.position[0]),y=float(env.position[1]),action=action,credit_action=credit_action,
            requested=event['requested'],executed=event['executed'],measured=event['measured'],
            contact=event['collision'],success=event['success'],intervention=False,
            dan=pulse.tolist(),weight_change=change,latency_ms=latency))
        if event['collision'] or event['success']:
            if plastic and event['collision']:
                # Terminal damage is learned BEFORE traces reset; no fictitious next image.
                terminal=memory.terminal_feedback(plastic=True,dt=world_config['dt']);changed+=terminal
                log[-1]['terminal_weight_change']=terminal
                if executed_details is not None:
                    duration=memory.config['pulse_seconds']
                    # Replay records preserve exact dose and same terminal coactivity.
                    for _ in range(int(round(duration/world_config['dt']))):
                        pre.append(np.zeros_like(executed_details['kc']));post.append(executed_details['mbon'])
                        dan.append(np.ones(2))
            break
    metrics=dict(collision=int(event['collision']),success=int(event['success']),
        timeout=int(not event['collision'] and not event['success']),duration_s=env.time,
        stationary_s=float(np.sum(np.abs(speed)<.05)*world_config['dt']),mean_speed=float(np.mean(speed)),
        path_efficiency_lower_bound=float(env.initial_distance/max(env.initial_distance,env.path)) if event['success'] else 0.,
        path_m=env.path,weight_change=changed,dose_left=float(memory.total_dose[0]),dose_right=float(memory.total_dose[1]),
        latency_p50_ms=float(np.median([r['latency_ms'] for r in log])),
        latency_p95_ms=float(np.quantile([r['latency_ms'] for r in log],.95)),
        flow_coverage=float(np.mean(coverages)) if coverages else 0.,
        unknown_fraction=float(np.mean(np.array(coverages)==0)) if coverages else 1.,
        intervention_fraction=0.,wall_seconds=perf_counter()-began,
        saturated_fraction=float(np.mean(memory.weights[memory.support]<=memory.config['minimum_weight']+1e-9)))
    replay=dict(kc=np.array(pre),post=np.array(post),dopamine=np.array(dan))
    if capture:
        replay.update(vectors=np.array(vectors,dtype=np.float32),alternatives=np.array(alternatives,dtype=np.float32),
            actions=np.array(actions),times=np.array(times),
            contact_time=np.array(env.time if event['collision'] else np.inf))
    return metrics,log,replay


def run(out,smoke=False):
    out.mkdir(parents=True,exist_ok=False)
    config=json.loads((MODULE/'dopamine_config.json').read_text())
    world=json.loads((MODULE/'config.json').read_text())
    if smoke:config.update(train_episodes=3,test_episodes=2,training_seeds=[41])
    dump(out/'config.json',config);dump(out/'world_config.json',world)
    shutil.copytree(MODULE,out/'code',ignore=shutil.ignore_patterns('__pycache__'))
    rows=[]
    for seed in config['training_seeds']:
        model=DopamineMemory(config,seed);baseline=DopamineMemory(config,seed)
        for episode in range(config['train_episodes']):
            scene=make_scene(world['scene_seed']+episode,world)
            metrics,log,replay=rollout(model,scene,world,plastic=True,explore=True)
            rows.append(dict(stage='train',arm='plastic',seed=seed,episode=episode,**metrics))
            dump(out/f'train_{seed}_{episode}.json',dict(scene=scene,trajectory=log))
            np.savez_compressed(out/f'replay_{seed}_{episode}.npz',**replay)
        model.save(out/f'memory_{seed}.npz')
        for arm,candidate in [('plastic',model),('frozen',baseline)]:
            for episode in range(config['test_episodes']):
                scene=make_scene(world['scene_seed']+20000+episode,world)
                metrics,log,_=rollout(candidate,scene,world,plastic=False,explore=False)
                rows.append(dict(stage='test',arm=arm,seed=seed,episode=episode,**metrics))
                dump(out/f'test_{arm}_{seed}_{episode}.json',dict(scene=scene,trajectory=log))
        print(f'dopamine seed={seed}: train={config["train_episodes"]}, paired held-out={config["test_episodes"]}',flush=True)
    with (out/'episodes.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    dump(out/'status.json',dict(kind='engineering_smoke' if smoke else 'online_pilot',
        formal_effectiveness_demonstrated=False,autograd_used=False,full_controls_completed=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();run(ROOT/args.out,args.smoke)
