"""Docking/continuation repair acceptance, with separate mapping and steering factors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import numpy as np
from common.experiment import save_json
from common.go2w.completion import CompletionParameters
from common.go2w.navigation import TerminalPathTracker
from transient_persistent.motion_heading import CourseParameters
from common.go2w.dynamic_continuation import ContinuationParameters
from channel_competition.dynamic_experiment import protocol,navigate,dynamic_summary
from channel_competition.continuation_experiment import response_diagnostics,passage_diagnostics
from channel_competition.joint_experiment import paired_safety_efficiency

HERE=Path(__file__).resolve().parent
DEFAULT=HERE/'results/dynamic_repair_03'
SOURCES=('common/go2w/navigation.py','common/go2w/completion.py',
    'common/go2w/dynamic_navigation.py','common/go2w/dynamic_continuation.py',
    'common/go2w/dynamic_sensing.py','common/go2w/simulation_video.py',
    'transient_persistent/registered_mapping.py','transient_persistent/goal_steering.py','transient_persistent/motion_heading.py',
    'channel_competition/dynamic_experiment.py','channel_competition/repair_experiment.py')


def snapshot(folder):
    folder.mkdir()
    for name in SOURCES:shutil.copy2(HERE.parent/name,folder/Path(name).name)


def setup(root):
    root.mkdir(parents=True,exist_ok=True)
    plan=protocol()
    plan.update(continuation=asdict(ContinuationParameters()),completion=asdict(CompletionParameters()),
        methods={name:dict(backend=backend,contexts=2,steering=steering,navigator='continuation')
            for name,backend,steering in [('ordinary','ordinary','ordinary'),('pfl_only','ordinary','pfl'),
                ('mapping_only','plastic','ordinary'),('combined','plastic','pfl')]},
        development_cases=[dict(seed=21301,name='dynamic_occluded',dynamic=True,occlusion=True,length=7.8,mirror=-1,phase=.3),
            dict(seed=22301,name='dynamic_occluded',dynamic=True,occlusion=True,length=7.9,mirror=1,phase=-.2),
            dict(seed=22302,name='dynamic_occluded',dynamic=True,occlusion=True,length=8.3,mirror=-1,phase=.5),
            dict(seed=22303,name='static_occluded',dynamic=False,occlusion=True,length=8.5,mirror=1,phase=1.1)],
        validation_seeds=[23301,23302,23303],
        validation_specs=[dict(length=8.1,mirror=1,phase=.1),dict(length=8.7,mirror=-1,phase=.8),dict(length=8.9,mirror=1,phase=1.4)],
        tasks=[task for task in plan['tasks'] if task['occlusion']],
        hypothesis='Consistent docking control/confirmation, posture-aware handoff, near-term collision and executable fallback checks, explicit waiting time, and forward rejoin improve the reviewed behavior chain.',
        comparison='Common repairs are engineering changes. A 2x2 mapping backend / steering factorial separates them from biological readout; same seeds, sensor interfaces, planner, PI and policy. Closed-loop observations can differ with trajectories.',
        selection='All implementation changes precede acceptance. Viewed cases are development only. Freeze before 24 new-seed episodes, retain every failure and do not tune after validation.',
        primary='Unchanged true pose/speed/dwell and contact thresholds. Report goal-region entry, true precision arrival, declaration, waiting and docking separately; no aggregate quality score.',
        predecessor='dynamic_repair_02',
        stage_cases=dict(grid_regression=[dict(seed=22303,name='static_occluded',dynamic=False,occlusion=True,length=8.5,mirror=1,phase=1.1)]),
        development_revisions=[dict(stage='develop',decision='Reproduction of the selected terminal/common repair plus the blocked-goal-grid correction. Earlier complete-exit and projected-uncertainty variants were rejected; their snapshots and failed episodes remain in dynamic_repair_03. Previously viewed seeds are development only.')])
    with (root/'development_protocol.json').open('x',encoding='utf8') as file:
        json.dump(plan,file,ensure_ascii=False,indent=2)


def run(root,stage,workers):
    validating=stage=='validate'
    plan=json.loads((root/('frozen.json' if validating else 'development_protocol.json')).read_text(encoding='utf8'))
    if validating:
        for name in SOURCES:
            if (HERE.parent/name).read_bytes()!=(root/'frozen_code'/Path(name).name).read_bytes():
                raise RuntimeError('Controller changed after freeze: '+name)
    folder=root/stage;folder.mkdir();snapshot(folder/'controller_code')
    cases=([dict(task,seed=seed,**plan['validation_specs'][i]) for i,seed in enumerate(plan['validation_seeds']) for task in plan['tasks']]
           if validating else plan.get('stage_cases',{}).get(stage,plan['development_cases']))
    methods=plan['methods'] if validating else {k:v for k,v in plan['methods'].items() if k in ('ordinary','combined')}
    jobs=[(folder,name,item,{k:v for k,v in case.items() if k!='seed'},case['seed'],plan,True)
          for case in cases for name,item in methods.items()]
    save_json(folder/'protocol.json',dict(plan=plan,cases=cases,methods=methods,episodes=len(jobs),stage=stage))
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(navigate,jobs))
    save_json(folder/'episodes.json',rows)


def freeze(root):
    plan=json.loads((root/'development_protocol.json').read_text(encoding='utf8'))
    plan['continuation']=asdict(ContinuationParameters(**plan['continuation']))
    plan['terminal']=dict(TerminalPathTracker.terminal_parameters)
    plan['motion_heading']=asdict(CourseParameters())
    plan['track_maximum_age_s']=1.2
    save_json(root/'development_protocol.json',plan)
    with (root/'frozen.json').open('x',encoding='utf8') as file:
        file.write((root/'development_protocol.json').read_text(encoding='utf8'))
    snapshot(root/'frozen_code')


def diagnose(root,stage):
    for source in sorted((root/stage).glob('*.npz')):
        a=np.load(source);row=json.loads(source.with_suffix('.json').read_text(encoding='utf8'))
        bad=np.flatnonzero(a['clearance']<.05)
        dock=np.flatnonzero(a['mode']==4)
        center=int(bad[0]) if len(bad) else int(dock[0]) if len(dock) else len(a['time'])-1
        indices=np.unique(np.r_[np.arange(max(0,center-150),min(len(a['time']),center+51),25),len(a['time'])-1])
        print(source.stem,flush=True)
        for i in indices:
            print(dict(t=round(float(a['time'][i]),2),pose=a['observed_pose'][i].round(3).tolist(),
                desired=a['desired'][i].round(3).tolist(),measured=a['measured'][i].round(3).tolist(),
                clearance=round(float(a['clearance'][i]),3),near=round(float(a['near_clearance'][i]),3),
                brake=round(float(a['brake_clearance'][i]),3),feasible=int(a['feasible_candidates'][i]),
                recovery=bool(a['recovery'][i]),reserve=bool(a['reserve_reused'][i]),
                mode=str(a['terminal_mode'][i]),blocked=int(a['completion_blocked'][i]),
                target=a['target'][i].round(3).tolist(),
                actors=a['actor_centers'][i].round(2).tolist(),tracks=a['track_centers'][i].round(2).tolist()),flush=True)


def terminal_diagnostics(row):
    with np.load(row['source']) as a:
        indices=np.flatnonzero(a['mode']==4)
        return dict(terminal_entry_pi_integral=a['pi_integral'][indices[0]].tolist() if len(indices) else None,
            final_true_dwell_s=float(a['true_dwell_s'][-1]),
            final_heading_sigma_rad=float(np.sqrt(a['heading_variance'][-1])),
            terminal_desired_actual_yaw_rmse=float(np.sqrt(np.mean((a['desired'][indices,1]-a['true_twist'][indices,1])**2))) if len(indices) else None,
            final_completion_blocked=int(a['completion_blocked'][-1]))


def videos(root):
    from common.go2w.simulation_video import render
    if not (root/'validate/episodes.json').exists():
        plan=json.loads((root/'development_protocol.json').read_text(encoding='utf8'))
        previous=root.parent/plan['predecessor']/'develop_selected'
        selected=[(previous/'ordinary_dynamic_occluded_s21303.npz','review_ordinary_repaired'),
                  (previous/'combined_dynamic_occluded_s21301.npz','review_combined_repaired'),
                  (root/'grid_regression/combined_static_occluded_s22303.npz','grid_regression_combined')]
        for source,name in selected:render(source,root/'videos'/f'{name}.mp4')
        return
    rows=json.loads((root/'validate/episodes.json').read_text(encoding='utf8'))
    selected=[]
    for method in ('ordinary','combined'):
        row=next(r for r in rows if r['method']==method and r['task']=='dynamic_occluded')
        render(row['source'],root/'videos'/f'validation_{method}_dynamic.mp4')
        selected.append(row['source'])
    failures=[r for r in rows if not r['safe_completed'] and r['source'] not in selected]
    row=failures[0] if failures else next(r for r in rows if r['method']=='combined' and r['task']=='static_occluded')
    render(row['source'],root/'videos'/('validation_failure.mp4' if failures else 'validation_combined_static.mp4'))


def report(root):
    stages={p.parent.name:json.loads(p.read_text(encoding='utf8')) for p in root.glob('*/episodes.json')}
    rows=[r for group in stages.values() for r in group];valid=stages.get('validate',[])
    plan=json.loads((root/('frozen.json' if (root/'frozen.json').exists() else 'development_protocol.json')).read_text(encoding='utf8'))
    old=HERE/'results/dynamic_continuation_01/validate'
    comparisons=[]
    for stage,group in stages.items():
        if stage=='validate':continue
        for row in group:
            label={'ordinary':'ordinary_new','combined':'bio_new'}[row['method']]
            path=old/f'{label}_{row["task"]}_s{row["seed"]}.json'
            if not path.exists():continue
            before=json.loads(path.read_text(encoding='utf8'))
            comparisons.append(dict(stage=stage,method=row['method'],task=row['task'],seed=row['seed'],
                before={k:before[k] for k in ('safe_completed','collision','elapsed_s','wait_seconds','mode_seconds')},
                after={k:row[k] for k in ('safe_completed','collision','elapsed_s','wait_seconds','mode_seconds','confirmation_delay_s','completion_block_seconds')}))
    summaries=[]
    for name in plan['methods']:
        group=[r for r in valid if r['method']==name]
        if not group:continue
        summaries.append(dict(method=name,goal_region_entries=sum(r['first_goal_region_s'] is not None for r in group),
            physical_arrivals=sum(r['physically_arrived'] for r in group),declarations=sum(r['reported_complete'] for r in group),
            median_wait_s=float(np.median([r['wait_seconds'] for r in group])),
            median_dock_s=float(np.median([r['mode_seconds']['dock'] for r in group])),
            median_confirmation_delay_s=float(np.median([r['confirmation_delay_s'] for r in group if r['confirmation_delay_s'] is not None])) if any(r['confirmation_delay_s'] is not None for r in group) else None))
    result=dict(protocol=plan,stages=stages,development_pairs=comparisons,
        validation=dynamic_summary(valid,plan['deadline_s']) if valid else [],behavior=summaries,
        by_condition={name:dynamic_summary([r for r in valid if r['task']==name],plan['deadline_s']) for name in sorted({r['task'] for r in valid})},
        paired={name+'_versus_'+reference:paired_safety_efficiency(valid,name,reference) for name,reference in
                [('pfl_only','ordinary'),('mapping_only','ordinary'),('combined','mapping_only'),('combined','pfl_only')]} if valid else {},
        diagnostics=[dict(method=r['method'],task=r['task'],seed=r['seed'],**response_diagnostics(r),**passage_diagnostics(r),**terminal_diagnostics(r)) for r in rows],
        costs=dict(physical_episodes=len(rows),development_episodes=len(rows)-len(valid),validation_episodes=len(valid),
            simulated_seconds=sum(r['simulated_seconds'] for r in rows),episode_wall_seconds=sum(r['wall_seconds'] for r in rows),
            control_samples=sum(r['control_samples'] for r in rows),new_training=0,new_body_calibration=0,
            pretrained_policy_parameters=195984,pretraining_cost=None,monetary_cost=None),
        videos=[json.loads(p.read_text(encoding='utf8')) for p in (root/'videos').glob('*.json')])
    if plan.get('predecessor'):
        prior_path=root.parent/plan['predecessor']/'report.json'
        prior=json.loads(prior_path.read_text(encoding='utf8'))
        result['previous_batch']=dict(source=str(prior_path),costs=prior['costs'],validation=prior['validation'],
            stages=prior['stages'],paired=prior['paired'],diagnostics=prior['diagnostics'],
            videos=[json.loads(p.read_text(encoding='utf8')) for p in (prior_path.parent/'videos').glob('*.json')],
            selected_development=[r for r in prior['development_pairs'] if r['stage']=='develop_selected'],
            status='Failed fixed validation; viewed cases were used only for subsequent development.')
        result['total_repair_costs']={key:result['costs'][key]+prior['costs'][key] for key in
            ('physical_episodes','development_episodes','validation_episodes','simulated_seconds','episode_wall_seconds','control_samples')}
    result['acceptance']=plan.get('acceptance_decision','See recorded validation; no safety guarantee is inferred from unit tests.')
    save_json(root/'report.json',result)
    if root.resolve()==DEFAULT.resolve():save_json(HERE/'repair_results.json',result)
    for stage,group in stages.items():
        print(stage,json.dumps([dict(method=s['method'],episodes=s['episodes'],safe=s['safe_completed'],
            physical=s['physical_arrivals'],collisions=s['collision']) for s in dynamic_summary(group,plan['deadline_s'])]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('setup','run','freeze','report','diagnose','videos'))
    parser.add_argument('--root',type=Path,default=DEFAULT)
    parser.add_argument('--stage',default='develop')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.action=='run':run(args.root,args.stage,args.workers)
    elif args.action=='diagnose':diagnose(args.root,args.stage)
    else:globals()[args.action](args.root)


if __name__=='__main__':main()
