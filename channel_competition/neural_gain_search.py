"""Small physical cross-entropy search over neural gains, not action planning.

Every candidate remains the same direct recurrent neural controller. MuJoCo
contact/progress supplies offline parameter-selection feedback only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from common.experiment import save_json
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_simulation import protocol
from channel_competition.dynamic_mppi_experiment import run_job
from channel_competition.five_method_comparison import cases


ROOT = Path('channel_competition/results/coordinated_learning_01')
GROUPS = [('raw_motion_goal',), ('anticipation.raw_horizon',),
    ('anticipation.raw_brake_gain',), ('raw_brake',), ('raw_turn_brake',),
    ('raw_local_hazard',), ('raw_turn',)]
NAMES = ['motion_choice','prediction_time','dynamic_brake','motor_brake',
         'turn_brake','geometry_inhibition','turn_readout']


def fitness(row):
    """Task feedback up to first contact, even for older full-length records."""
    with np.load(row['source']) as a:
        times=a['time']+.02
        stop=min((e['physics_time_s'] for e in row['contact_events']),default=float(times[-1]))
        pose=a['pose'][times <= stop+.02]
    direction=np.asarray(row['spec']['goal'])[:2]-np.asarray(row['spec']['start'])[:2]
    direction=direction/np.linalg.norm(direction)
    progress=float(((pose[:,:2]-np.asarray(row['spec']['start'])[:2])@direction).max())
    return 5.*progress+50.*row['safe_completed']-30.*row['collision']-10.*row['footprint_boundary_violation']-20.*row['tilt_violation']-.1*stop


def search(folder,initial,generations=3,population=6,workers=3,spread_scale=1.):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'history.json').exists():
        raise FileExistsError('Use a new folder to retain completed search history.')
    torch.set_num_threads(1)
    payload=torch.load(initial,map_location='cpu',weights_only=False)
    rng=np.random.default_rng(98617)
    center=np.zeros(len(GROUPS));spread=np.array([.5,.4,.6,.5,.6,.3,.35])*spread_scale
    lower=np.log([.2,.25,.15,.3,.1,.5,.5]);upper=np.log([2.,1.5,4.,2.,3.,2.,2.])
    selected=[c for c in cases() if c['spec']['name'] in
        ('five_mixed_normal_left','five_mixed_phase_plus2_right')]
    save_json(folder/'protocol.json',dict(initial=str(initial),groups=NAMES,generations=generations,
        population=population,seed=98617,task_names=[c['spec']['name'] for c in selected],
        initial_log_std=spread.tolist(),ratio_lower=np.exp(lower).tolist(),ratio_upper=np.exp(upper).tolist(),
        fitness='Per case: 5*max pre-contact forward progress(m) +50*safe traversal -30*actual contact -10*map violation -20*tilt -0.1*pre-contact time(s). Pair score=min+0.2*mean. Elite 2, 50% center smoothing, std floor 0.12.',
        authority='Offline search of seven neural gain groups, no controller replacement or online action optimization. Body, perception, 0.9 m/s speed limit and direct network authority unchanged.',
        stop_on_contact=True,scope='Development tuning on two known failures; remaining and new cases are evaluated after selection. Not PPO or an equal-budget baseline comparison.'))
    shutil.copy2(initial,folder/'initial.pt');snapshot(folder)
    history=[];began=time.perf_counter()
    for generation in range(generations):
        samples=np.clip(center+rng.normal(size=(population,len(center)))*spread,lower,upper)
        if generation:samples[0]=center
        candidates=[];jobs=[]
        for index,point in enumerate(samples):
            label=f'g{generation+1:02}_c{index+1:02}'
            target=folder/label;target.mkdir()
            candidate=deepcopy(payload)
            for group,delta in zip(GROUPS,point):
                for key in group:
                    gain=torch.nn.functional.softplus(payload['model'][key])*float(np.exp(delta))
                    candidate['model'][key]=torch.log(torch.expm1(gain))
            candidate['training']=dict(source=str(initial),new_optimizer_steps=0,
                physical_parameter_search=dict(generation=generation+1,candidate=index+1,
                    gain_ratios=dict(zip(NAMES,np.exp(point).tolist()))))
            checkpoint=target/'controller.pt';torch.save(candidate,checkpoint)
            candidates.append(dict(label=label,checkpoint=str(checkpoint),log_ratios=point.tolist(),episodes=[]))
            for case in selected:
                episode=target/case['spec']['name'];episode.mkdir()
                plan=protocol();plan.update(deadline_s=60.,bio_checkpoint=str(checkpoint.resolve()),
                    sampling_mode='deployment',stop_on_contact=True)
                jobs.append((index,(episode,case,plan,label)))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending={pool.submit(run_job,job):i for i,job in jobs}
            for future in as_completed(pending):
                i=pending[future];row=future.result();candidates[i]['episodes'].append(row)
                save_json(folder/candidates[i]['label']/'episodes.json',candidates[i]['episodes'])
                print('search',candidates[i]['label'],row['task'],'safe',row['safe_completed'],
                    'contact',row['collision'],'score',round(fitness(row),2),flush=True)
        for candidate in candidates:
            values=[fitness(row) for row in candidate['episodes']]
            candidate['score']=min(values)+.2*float(np.mean(values))
            candidate['safe_cases']=sum(row['safe_completed'] for row in candidate['episodes'])
        elite=sorted(candidates,key=lambda c:c['score'],reverse=True)[:2]
        points=np.asarray([c['log_ratios'] for c in elite])
        center=.5*center+.5*points.mean(0)
        spread=np.maximum(.12,.5*spread+.5*points.std(0))
        history.extend(candidates)
        save_json(folder/'history.json',history)
        best=max(history,key=lambda c:c['score'])
        shutil.copy2(best['checkpoint'],folder/'selected.pt')
        save_json(folder/'selection.json',dict(label=best['label'],score=best['score'],
            safe_cases=best['safe_cases'],gain_ratios=dict(zip(NAMES,np.exp(best['log_ratios']).tolist())),
            physical_episodes=sum(len(c['episodes']) for c in history),
            simulated_seconds=sum(r['simulated_seconds'] for c in history for r in c['episodes']),
            worker_wall_seconds=sum(r['wall_seconds'] for c in history for r in c['episodes']),
            search_wall_seconds=time.perf_counter()-began,new_optimizer_steps=0,
            parameter_search_generations=generation+1))
        print('generation',generation+1,'best',best['label'],'safe',best['safe_cases'],
            'score',round(best['score'],2),flush=True)
        if best['safe_cases']==len(selected):
            break


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'physical_search')
    p.add_argument('--initial',type=Path,default=ROOT/'normalized_v11_initial.pt')
    p.add_argument('--generations',type=int,default=3)
    p.add_argument('--population',type=int,default=6)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--spread-scale',type=float,default=1.)
    a=p.parse_args();search(a.output,a.initial,a.generations,a.population,a.workers,a.spread_scale)


if __name__=='__main__':main()
