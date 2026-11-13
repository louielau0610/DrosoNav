"""Reliability revision: stopping continuation and persistent bypass/rejoin routes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import numpy as np
from common.experiment import save_json
from common.go2w.dynamic_continuation import ContinuationParameters
from common.go2w.coordination_task import FOOTPRINT
from channel_competition.dynamic_experiment import (protocol as original_protocol,navigate,
    dynamic_summary,decision_diagnostics)
from channel_competition.joint_experiment import paired_safety_efficiency,episode_rate_intervals

HERE=Path(__file__).resolve().parent
DEFAULT=HERE/'results/dynamic_continuation_01'
SOURCES=('common/go2w/dynamic_continuation.py','common/go2w/dynamic_navigation.py',
    'common/go2w/dynamic_sensing.py','transient_persistent/goal_steering.py',
    'transient_persistent/registered_mapping.py','channel_competition/dynamic_experiment.py',
    'channel_competition/continuation_experiment.py')


def setup(root):
    root.mkdir(parents=True,exist_ok=False)
    plan=original_protocol()
    plan.update(continuation=asdict(ContinuationParameters()),
        methods={name:dict(backend='plastic' if 'bio' in name else 'ordinary',contexts=2,
            steering='pfl' if 'bio' in name else 'ordinary',navigator='continuation' if 'new' in name else 'sampled')
            for name in ('ordinary_old','bio_old','ordinary_new','bio_new')},
        development_seeds=[20301,20302],validation_seeds=[21301,21302,21303],
        validation_specs=[dict(length=7.8,mirror=-1,phase=.3),dict(length=8.2,mirror=1,phase=-.6),dict(length=8.6,mirror=-1,phase=1.3)],
        hypothesis='A persistent executable bypass/rejoin path and brake/hold suffix reduce action reversals and improve safe passage using the same heading algorithms and obstacle observations.',
        selection='Develop on previously viewed failures/successes; keep all episodes. Freeze after a concrete reliability decision, then run all four methods on new seeds without further tuning.',
        comparison='Two by two: old/new shared planner and ordinary/plastic+PFL frontend. All sensing, tracker, PFL parameters, PI, policy and physical events unchanged.',
        primary='Safe physical arrival and declared completion; collisions/footprint violations; paired safe time and path efficiency. Descriptive route changes, direction reversals, wait/exit timing and infeasible duration are separate.',
        development_revisions=[])
    save_json(root/'development_protocol.json',plan)
    old=HERE/'results/dynamic_navigation_01'
    diagnostics=[]
    for folder,seed in [('validate',20301),('video_reproduction',20302)]:
        source=old/folder/f'bio_goal_dynamic_occluded_s{seed}.npz'
        row=json.loads(source.with_suffix('.json').read_text(encoding='utf8'))
        diagnostics.append(dict(source=str(source),seed=seed,decision_switches=row['decision_switches'],
            no_feasible_plans=row['no_feasible_plans'],wait_seconds=row['wait_seconds'],
            mode_seconds=row['mode_seconds'],**response_diagnostics(row)))
    save_json(root/'prior_diagnosis.json',dict(cases=diagnostics,physical_episodes=0,
        interpretation='Inspect planner target changes, saturated desired yaw and realized response before first contact; descriptive alignment does not isolate causality.'))


def response_diagnostics(row):
    with np.load(row['source']) as a:
        violations=np.flatnonzero(a['clearance']<.05)
        end=min(9.,float(a['time'][violations[0]]) if len(violations) else row['elapsed_s'])
        pre=(a['time']>=2.)&(a['time']<end)
        moving=pre&(a['mode']!=0)&(a['mode']!=4)
        turns=a['desired'][:,1];actual=a['true_twist'][:,1]
        turn_reversals=int(((turns[1:]*turns[:-1]<0)&(abs(turns[1:]-turns[:-1])>.4)&pre[1:]).sum())
        forward_reversals=int(((a['desired'][1:,0]*a['desired'][:-1,0]<0)&pre[1:]).sum())
        return dict(precontact_window_s=[2.,end],
            desired_yaw_reversals=turn_reversals,forward_reverse_changes=forward_reversals,
            moving_yaw_saturation_fraction=float((abs(turns[moving])>=.949).mean()) if moving.any() else None,
            desired_actual_yaw_rmse=float(np.sqrt(np.mean((turns[pre]-actual[pre])**2))) if pre.any() else None)


def passage_diagnostics(row):
    with np.load(row['source']) as a:
        no_plan=a['feasible_candidates']==0
        changes=np.diff(np.r_[False,no_plan,False].astype(int))
        lengths=np.flatnonzero(changes==-1)-np.flatnonzero(changes==1)
        x_extent=FOOTPRINT[0]*abs(np.cos(a['pose'][:,2]))+FOOTPRINT[1]*abs(np.sin(a['pose'][:,2]))
        crossing=a['actor_centers'][:,0,0]
        band=abs(a['pose'][:,0]-crossing)<x_extent+.23+.05
        exited=a['pose'][:,0]-x_extent > crossing+.23+.05
        stable=np.convolve(exited.astype(int),np.ones(30,dtype=int),mode='valid')==30 if len(exited)>=30 else []
        found=np.flatnonzero(stable)
        return dict(longest_no_candidate_s=float(lengths.max()*.02) if len(lengths) else 0.,
            crossing_band_seconds=float(band.sum()*.02),
            crossing_exit_s=float(a['time'][found[0]+29]+.02) if len(found) else None,
            mode_switches_per_nondocking_second=float(row['decision_switches']/max(.02,(a['mode']!=4).sum()*.02)),
            route_replacements=int(a['route_changes'][-1]) if 'route_changes' in a else None)


def snapshot(folder):
    folder.mkdir()
    for name in SOURCES: shutil.copy2(HERE.parent/name,folder/Path(name).name)


def run(root,stage,workers,methods=None,pilot=False,task_names=None):
    plan=json.loads((root/('frozen.json' if stage=='validate' else 'development_protocol.json')).read_text(encoding='utf8'))
    folder=root/stage;folder.mkdir()
    snapshot(folder/'controller_code')
    selected={k:v for k,v in plan['methods'].items() if methods is None or k in methods}
    seeds=plan['validation_seeds'] if stage=='validate' else plan['development_seeds'][:1 if pilot else 2]
    tasks=plan['tasks'] if not pilot else [t for t in plan['tasks'] if t['name']=='dynamic_occluded']
    if task_names is not None: tasks=[task for task in tasks if task['name'] in task_names]
    jobs=[]
    for index,seed in enumerate(seeds):
        spec_update=plan['validation_specs'][index] if stage=='validate' else [dict(length=7.6,mirror=-1,phase=.7),dict(length=8.4,mirror=1,phase=-.4)][index]
        for task in tasks:
            spec=dict(task,**spec_update)
            for name,item in selected.items(): jobs.append((folder,name,item,spec,seed,plan,True))
    save_json(folder/'protocol.json',dict(plan=plan,stage=stage,methods=selected,seeds=seeds,episodes=len(jobs)))
    with ProcessPoolExecutor(max_workers=workers) as pool: rows=list(pool.map(navigate,jobs))
    save_json(folder/'episodes.json',rows)


def freeze(root):
    path=root/'frozen.json'
    with path.open('x',encoding='utf8') as file: file.write((root/'development_protocol.json').read_text(encoding='utf8'))
    snapshot(root/'frozen_code')


def report(root):
    stages={p.parent.name:json.loads(p.read_text(encoding='utf8')) for p in root.glob('*/episodes.json')}
    rows=[r for group in stages.values() for r in group];valid=stages.get('validate',[])
    plan=json.loads((root/('frozen.json' if (root/'frozen.json').exists() else 'development_protocol.json')).read_text(encoding='utf8'))
    result=dict(protocol=plan,stages=stages,
        validation=dynamic_summary(valid,plan['deadline_s']) if valid else [],
        by_condition={name:dynamic_summary([r for r in valid if r['task']==name],plan['deadline_s']) for name in sorted({r['task'] for r in valid})},
        paired={name+'_versus_'+reference:paired_safety_efficiency(valid,name,reference) for name,reference in
            [('ordinary_new','ordinary_old'),('bio_new','bio_old'),('bio_new','ordinary_new')]} if valid else {},
        intervals=episode_rate_intervals(valid) if valid else [],
        decisions=[dict(**decision_diagnostics(r),**response_diagnostics(r),**passage_diagnostics(r),switches=r['decision_switches'],
            no_feasible_plans=r['no_feasible_plans'],wait_s=r['wait_seconds']) for r in valid],
        costs=dict(physical_episodes=len(rows),development_episodes=len(rows)-len(valid),validation_episodes=len(valid),
            simulated_seconds=sum(r['simulated_seconds'] for r in rows),episode_wall_seconds=sum(r['wall_seconds'] for r in rows),
            control_samples=sum(r['control_samples'] for r in rows),new_training=0,new_body_calibration=0,
            diagnostic_replay_frames=plan.get('offline_diagnostic_replay',{}).get('frames',0),
            pretrained_policy_parameters=195984,pretraining_cost=None,monetary_cost=None),
        videos=[json.loads(p.read_text(encoding='utf8')) for p in (root/'videos').glob('*.json')])
    target=HERE/'continuation_results.json' if root.resolve()==DEFAULT.resolve() else root/'report.json'
    save_json(target,result)
    for stage,group in stages.items():
        print(stage,json.dumps([dict(method=s['method'],episodes=s['episodes'],safe=s['safe_completed'],
            physical=s['physical_arrivals'],collisions=s['collision']) for s in dynamic_summary(group,plan['deadline_s'])]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('setup','run','freeze','report'))
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--stage',default='develop')
    parser.add_argument('--methods',nargs='+')
    parser.add_argument('--tasks',nargs='+')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    if args.action=='run':run(args.root,args.stage,args.workers,args.methods,args.pilot,args.tasks)
    else:globals()[args.action](args.root)


if __name__=='__main__':main()
