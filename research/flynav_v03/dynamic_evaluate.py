"""Sealed paired-world dynamic tests, legitimate motion removal and sequential timing."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from research.flynav_v03.features import ROOT
from research.flynav_v03.dynamic_run import read, rollout
from research.flynav_v03.dagger_evaluate import load_policy
from research.flynav_v03.formal import save_rows
from research.flynav_v03.experiment import save_json

OOD=['speed_ood','direction_ood','turn_ood','density_ood','low_texture','occlusion','noise','frame_drop']


def annotate_waits(trace,world,radii):
    """Offline resume-forward risk; a stopped robot's current velocity is not a safe-path test."""
    blocked=0.;free=0.;times=np.linspace(0,2,21);acceleration=world['linear_acceleration'];speed=world['max_speed']
    for row in trace:
        state=row['before'];v=state['motion'][0];t=np.maximum(times-world['dt'],0)
        accel_time=np.minimum(t,max(0,(speed-v)/acceleration))
        distance=v*times+.5*acceleration*accel_time**2+acceleration*accel_time*(t-accel_time)
        heading=state['heading'];forward=np.array([np.cos(heading),np.sin(heading)])
        path=np.array(state['position'])+distance[:,None]*forward
        objects=np.array(state['obstacles'])[None]+times[:,None,None]*np.array(state['obstacle_velocities'])[None]
        gap=np.linalg.norm(objects-path[:,None],axis=-1)-np.array(radii)-world['robot_radius']
        risk=bool(gap.min()<.1);row['resume_forward_blocked_proxy_2s']=risk
        if abs(row['measured'][0])<.05:
            blocked+=risk*world['dt'];free+=(not risk)*world['dt']
    return dict(necessary_wait_proxy_s=blocked,unnecessary_wait_proxy_s=free)


def evaluate_job(out_string,strategy,seed,path_string):
    torch.set_num_threads(1);out=Path(out_string);cfg=read(out/'config.json');world=read(out/'world.json')
    oracle=strategy=='Oracle';model=None if oracle else load_policy(Path(path_string))[0]
    main=read(out/'sealed_test_scenes.json');motion=read(out/'sealed_motion_scenes.json');rows=[]
    settings=[('main','clean',main)]
    if not strategy.startswith('PriorStandard'):
        # First hard world of each category: multiplying easy speeds would not be speed OOD.
        ood=[next(s for s in main if s['category']==category and s['difficulty']=='hard') for category in ['static','approach','crossing','overtake','smooth','multiple']]
        settings += [('ood',c,ood) for c in OOD]
        settings += [('motion','full',motion)]
        if not oracle:settings += [('motion','no_motion',motion)]
    for mode,condition,scenes in settings:
        for scene in scenes:
            m,trace=rollout(model,scene,world,condition=condition if mode=='ood' else 'clean',oracle=oracle,
                motion_history=mode=='motion',no_motion=condition=='no_motion')
            radii=scene['radii']*2 if condition=='density_ood' else scene['radii']
            m.update(annotate_waits(trace,world,radii))
            m['arrival_time_s']=m['duration_s'] if m['success'] else None
            m['history_prefix_steps']=10 if mode=='motion' else 0
            m['total_environment_steps']=m['environment_steps']+m['history_prefix_steps']
            if not oracle:assert m['teacher_queries']==0 and m['teacher_takeovers']==0
            variant=scene.get('pair_variant','single')
            row=dict(strategy=strategy,seed=seed,scene=scene['seed'],category=scene['category'],difficulty=scene['difficulty'],
                mode=mode,condition=condition,variant=variant,trace_strategy=strategy,evaluation_reused_from='',replayed_this_group=1,**m);rows.append(row)
            save_json(out/'final/trajectories'/f'{strategy}_{seed}_{mode}_{condition}_{scene["seed"]}_{variant}.json',dict(scene=scene,metric=row,trajectory=trace))
        save_rows(out/f'parts/evaluate_{strategy}_{seed}.csv',rows)
        sub=[r for r in rows if r['mode']==mode and r['condition']==condition]
        print('TEST',strategy,seed,mode,condition,'success',np.mean([r['success'] for r in sub]),'collision',np.mean([r['collision'] for r in sub]),flush=True)
    return dict(strategy=strategy,seed=seed,episodes=len(rows),environment_steps=sum(r['total_environment_steps'] for r in rows),teacher_queries=sum(r['teacher_queries'] for r in rows))


def evaluate(out):
    assert (out/'training_complete.json').exists(), 'No test opening before all registered training/selection.'
    assert (out/'frozen.json').exists();cfg=read(out/'config.json');folder=out/'final';folder.mkdir(exist_ok=False);(folder/'trajectories').mkdir()
    save_json(folder/'unblinding.json',dict(all_training_complete=True,training_changes_after_test=False))
    jobs=[];aliases=[];zero_representatives={}
    for arm in cfg['arms']:
        for base in cfg['models']:
            for seed in cfg['training_seeds']:
                name=base+'_'+arm;path=out/'checkpoints'/f'{name}_{seed}_selected.pt'
                phase=read(out/f'selected_{arm}_{seed}.json')[base];identity=(base,seed)
                if phase==0 and identity in zero_representatives:
                    original,original_path=zero_representatives[identity]
                    a=torch.load(path,weights_only=False)['state'];b=torch.load(original_path,weights_only=False)['state']
                    assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a), 'Only identical r0 policies may share deterministic evaluation.'
                    aliases.append(dict(strategy=name,seed=seed,trace_strategy=original));continue
                if phase==0:zero_representatives[identity]=(name,path)
                jobs.append((name,seed,path))
    save_json(out/'evaluation_aliases.json',aliases)
    for base in ['BioTrainable','UnstructuredSmall']:
        for seed in cfg['training_seeds']:
            jobs.append(('PriorStandard_'+base,seed,ROOT/'results/flynav_v03_recovery_A_20261030_02/checkpoints'/f'{base}_Standard_{seed}_selected.pt'))
    jobs.append(('Oracle',0,Path('unused')));start=perf_counter();results=[]
    with ProcessPoolExecutor(max_workers=cfg['evaluation_workers']) as pool:
        tasks=[pool.submit(evaluate_job,str(out),n,s,str(p)) for n,s,p in jobs]
        for t in as_completed(tasks):results.append(t.result());save_json(out/'evaluation_progress.json',results)
    import csv
    rows=[]
    for p in sorted((out/'parts').glob('evaluate_*.csv')):
        with p.open(encoding='utf-8-sig') as f:rows+=list(csv.DictReader(f))
    actual_rows=list(rows)
    for alias in aliases:
        sub=[r for r in actual_rows if r['strategy']==alias['trace_strategy'] and int(r['seed'])==alias['seed']]
        rows.extend(dict(r,strategy=alias['strategy'],evaluation_reused_from=alias['trace_strategy'],replayed_this_group=0) for r in sub)
    save_rows(out/'episode_metrics.csv',rows)
    save_json(out/'evaluation_complete.json',dict(jobs=results,episodes=len(actual_rows),metric_rows=len(rows),aliases=aliases,wall_seconds=perf_counter()-start,
        environment_steps=sum(r['environment_steps'] for r in results),student_online_teacher_queries=0,student_takeovers=0))


def timing(out):
    torch.set_num_threads(1);cfg=read(out/'config.json');world=read(out/'world.json');scenes=read(out/'sealed_test_scenes.json')[:2];rows=[];frames=[]
    for base in cfg['models']:
        strategy=base+'_Curriculum';model,_=load_policy(out/'checkpoints'/f'{strategy}_41_selected.pt');model.risk_head.requires_grad_(False);lat=[];phys=[]
        for scene in scenes:
            _,trace=rollout(model,scene,world,timing=True)
            for t in trace:
                if t['ready']:
                    lat.append(t['latency_ms']);phys.append(t['physics_ms'])
                    frames.append(dict(strategy=strategy,seed=41,scene=scene['seed'],step=t['before']['steps'],input_to_action_ms=t['latency_ms'],physics_ms=t['physics_ms']))
        rows.append(dict(strategy=strategy,frames=len(lat),worlds=2,seed=41,p50_ms=float(np.median(lat)),p95_ms=float(np.quantile(lat,.95)),physics_p50_ms=float(np.median(phys)),**model.counts()))
    save_rows(out/'latency.csv',rows);save_rows(out/'latency_frames.csv',frames)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--stage',choices=['evaluate','timing'],required=True);a=p.parse_args();globals()[a.stage](ROOT/a.out)
