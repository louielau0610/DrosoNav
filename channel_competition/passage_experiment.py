"""Interaction diagnosis, bounded development and frozen four-method acceptance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from common.experiment import save_json
from common.go2w.dynamic_prediction import MotionParameters
from common.go2w.dynamic_passage import PassageParameters
from channel_competition.dynamic_experiment import navigate, dynamic_summary
from channel_competition.repair_experiment import SOURCES
import numpy as np

HERE=Path(__file__).resolve().parent
DEFAULT=HERE/'results/dynamic_passage_04'
FILES=SOURCES+('common/go2w/dynamic_prediction.py','common/go2w/dynamic_passage.py',
    'common/go2w/planar_gyro.py','channel_competition/heading_calibration.py',
    'transient_persistent/bearing_rate_bias.py','channel_competition/inspect_passage.py',
    'channel_competition/passage_experiment.py','channel_competition/passage_diagnostics.py',
    'channel_competition/prediction_calibration.py')


def snapshot(folder):
    folder.mkdir()
    for name in FILES:shutil.copy2(HERE.parent/name,folder/Path(name).name)


def setup(root):
    root.mkdir(parents=True,exist_ok=True)
    plan=json.loads((HERE/'repair_results.json').read_text(encoding='utf8'))['protocol']
    for method in plan['methods'].values():method['navigator']='passage'
    plan.update(passage=asdict(PassageParameters()),motion_prediction=asdict(MotionParameters()),
        tilt_compensated_gyro=True,bearing_rate_bias=False,retain_occluded_occupancy=True,
        hypothesis='A complete tail-clear interaction with an exterior stopping endpoint prevents short-brake certificates from authorizing unrecoverable entry. A common fitted motion model supplies both means and directional bounds.',
        selection='Replay attribution precedes changes. All viewed seeds are development. No tuning after complete frozen validation.',
        prediction_assumptions='Observed axial motion; speed <=1.2 m/s and acceleration <=0.8 m/s^2. A bank of frequencies is fitted only after observed reversal; no event period, phase, position or future schedule enters the controller. Statistical prediction intervals are measured, not worst-case safety guarantees.',
        stages={},predecessor='dynamic_repair_03')
    dev=plan['development_cases']
    plan['stages']['pilot']=dict(cases=dev[:2],methods=['ordinary'])
    plan['development_cases']=dev+[
        dict(seed=21304,name='persistent_second',dynamic=True,occlusion=True,length=8.2,mirror=1,phase=.4,second_motion='persistent'),
        dict(seed=21305,name='independent_second',dynamic=True,occlusion=True,length=8.4,mirror=-1,phase=.4,second_motion='independent',second_phase=-1.)]
    plan['validation_cases']=[
        dict(seed=23301,name='static_occluded',dynamic=False,occlusion=True,length=8.1,mirror=1,phase=.1),
        dict(seed=23302,name='dynamic_occluded',dynamic=True,occlusion=True,length=8.7,mirror=-1,phase=.8),
        dict(seed=23303,name='persistent_second',dynamic=True,occlusion=True,length=8.9,mirror=1,phase=1.4,second_motion='persistent'),
        dict(seed=23304,name='independent_second',dynamic=True,occlusion=True,length=8.4,mirror=-1,phase=.6,second_motion='independent',second_phase=2.)]
    plan['stages']['develop_coupled']=dict(cases=[plan['development_cases'][i] for i in (0,1,3)],methods=['ordinary'])
    plan['stages']['interface_regression']=dict(cases=[plan['development_cases'][i] for i in (2,3)],
        methods=['ordinary','pfl_only'],navigator='continuation')
    with (root/'development_protocol.json').open('x',encoding='utf8') as f:json.dump(plan,f,indent=2)


def run(root,stage,workers):
    plan=json.loads((root/('frozen.json' if stage=='validate' else 'development_protocol.json')).read_text(encoding='utf8'))
    if stage=='validate':
        for name in FILES:
            if (HERE.parent/name).read_bytes()!=(root/'frozen_code'/Path(name).name).read_bytes():raise RuntimeError('Changed after freeze: '+name)
    folder=root/stage;folder.mkdir();snapshot(folder/'controller_code')
    settings=plan['stages'].get(stage,{})
    if 'navigator' in settings:
        for method in plan['methods'].values():method['navigator']=settings['navigator']
    cases=settings.get('cases',plan['validation_cases'] if stage=='validate' else plan['development_cases'])
    names=settings.get('methods',list(plan['methods']) if stage=='validate' else ['ordinary','combined'])
    jobs=[(folder,label,plan['methods'][label],{k:v for k,v in case.items() if k!='seed'},case['seed'],plan,True)
          for case in cases for label in names]
    save_json(folder/'protocol.json',dict(plan=plan,cases=cases,methods=names,episodes=len(jobs)))
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(navigate,jobs))
    save_json(folder/'episodes.json',rows)


def freeze(root):
    plan=json.loads((root/'development_protocol.json').read_text(encoding='utf8'))
    plan.update(passage=asdict(PassageParameters()),motion_prediction=asdict(MotionParameters()))
    save_json(root/'development_protocol.json',plan)
    with (root/'frozen.json').open('x',encoding='utf8') as f:json.dump(plan,f,indent=2)
    snapshot(root/'frozen_code')


def report(root):
    stages={};rows=[]
    for folder in sorted(root.iterdir()):
        source=folder/'episodes.json'
        if not source.is_file():continue
        episodes=json.loads(source.read_text(encoding='utf8'));rows.extend(episodes)
        stages[folder.name]=dict(episodes=episodes,summary=dynamic_summary(episodes,60.))
    coverage=[]
    for row in rows:
        a=np.load(row['source']);docking=a['mode']==4
        coverage.append(dict(method=row['method'],source=row['source'],
            terminal_samples=int(docking.sum()),
            terminal_two_sigma_coverage=float(np.mean(abs(a['heading_error'][docking])<=2*np.sqrt(a['heading_variance'][docking]))) if docking.any() else None,
            declaration=row['reported_complete'],ever_true_arrival=row['physically_arrived'],
            declaration_true_dwell_met=bool(a['true_dwell_s'][-1]>=.6-1e-9) if row['reported_complete'] else None,
            final_heading_error_rad=float(a['heading_error'][-1]),final_heading_sigma_rad=float(np.sqrt(a['heading_variance'][-1]))))
    cost=dict(physical_episodes=len(rows),simulated_seconds=sum(r['simulated_seconds'] for r in rows),
        episode_wall_seconds_sum=sum(r['wall_seconds'] for r in rows),
        controls=sum(len(np.load(r['source'])['time']) for r in rows),gradient_updates=0,new_body_calibration_episodes=0,
        external_pretraining_cost='unknown',monetary_cost='unknown',shared_policy_parameters=195984)
    result=dict(protocol=json.loads((root/'development_protocol.json').read_text(encoding='utf8')),
        stages=stages,cost=cost,heading_coverage=coverage,
        historical_diagnosis={name:json.loads((root/name).read_text(encoding='utf8'))
            for name in ('replay_review.json','replay_collision_22301.json','replay_collision_22302.json',
                         'heading_replay.json','heading_tilt_counterfactual.json') if (root/name).exists()})
    result['acceptance']=dict(passed=False,validation_executed='validate' in stages,
        decision='Keep the diagnostic and explicit interface fixes. PassageNavigator remains an experimental candidate; development has not established continuous safe passage. The bearing-rate bias candidate is disabled.',
        unresolved=['continuous dynamic passage without long waits/retreats',
                    'prediction-bound coverage under changing estimated reference',
                    'heading confidence and false completion declarations'],
        biological_advantage='not established')
    result['videos']={p.stem:str(p) for p in (root/'videos').glob('*.mp4')}
    save_json(root/'report.json',result)
    # Keep the repository report compact; full per-candidate data remain at
    # their recorded paths, including rejected development variants.
    compact=dict(result)
    compact['historical_diagnosis']={}
    for name,data in result['historical_diagnosis'].items():
        item=dict(source=str(root/name))
        if name.startswith('replay_'):
            item.update({k:data[k] for k in ('replay_plans','feasible_count_matches','maximum_command_difference','recovery_starts_s')})
            first=data['recovery_starts_s'][0]
            item['first_transition']=[w for w in data['windows'] if first-.11<=w['time_s']<=first+.001]
            item['prediction_error_p95_m']={obj:{str(h):float(np.quantile(
                [x['error_m'] for x in data['prediction_comparisons'] if x['obstacle']==obj and x['horizon_s']==h],.95))
                for h in (.3,.6,1.2)} for obj in ('crossing','occupying','robot_response')}
        else:
            items=data if isinstance(data,list) else data['results']
            item['episodes']=[dict(source=x['source'],maximum_replay_difference=x['maximum_replay_difference'],
                last_sample=x['records'][-1]) for x in items]
        compact['historical_diagnosis'][name]=item
    calibration=root/'prediction_calibration.json'
    if calibration.exists():
        compact['prediction_coverage']=[]
        for episode in json.loads(calibration.read_text(encoding='utf8'))['results']:
            for identity in ('crossing','occupying'):
                for h in (.3,.6,1.2,2.4,3.6):
                    entries=[x for x in episode['comparisons'] if x['obstacle']==identity and x['horizon_s']==h and 2<=x['time_s']<=12]
                    compact['prediction_coverage'].append(dict(source=episode['source'],obstacle=identity,horizon_s=h,
                        window_s=[2.,12.],samples=len(entries),coverage=float(np.mean([x['covered'] for x in entries])),
                        error_p95_m=float(np.quantile([x['error_m'] for x in entries],.95))))
    save_json(HERE/'passage_results.json',compact)
    print('physical episodes',len(rows),'stages',[(k,sum(r['safe_completed'] for r in v['episodes']),len(v['episodes'])) for k,v in stages.items()],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage');parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--root',type=Path,default=DEFAULT);args=parser.parse_args()
    if args.stage=='setup':setup(args.root)
    elif args.stage=='freeze':freeze(args.root)
    elif args.stage=='report':report(args.root)
    else:run(args.root,args.stage,args.workers)
