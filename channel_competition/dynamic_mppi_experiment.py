"""Small tuning and development comparison of causal constant-velocity MPPI."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import numpy as np

from common.experiment import save_json
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_simulation import navigate,protocol
from channel_competition.classical_navigation import BaselineParameters
from channel_competition.evaluation import episode_metrics,motion_metrics
from common.go2.world import DynamicCourse


def cases():
    """Authored development layouts; movers keep moving through repeated passes."""
    def task(name,objects,goal,seed,side=1,wide=2.8,yaw=0.):
        objects=deepcopy(objects)
        for obj in objects:
            obj['center'][1]*=side
            if 'motion' in obj:
                for offset in obj['motion']['offsets']:offset[1]*=side
        return dict(seed=seed,spec=dict(name=name,family='mixed' if any('motion' in o for o in objects) else 'static',
            pattern=name,start=[0.,0.,side*yaw],goal=[goal,0.,0.],length=goal,
            limits=[-1.3,goal+1.3,-wide,wide],occlusion=True,objects=objects))
    def wall(name,x,y,half=.9):return dict(name=name,center=[x,y],half_size=[.18,half])
    def crossing(x,extent=2.4):
        duration=2*extent/.45
        return dict(name='crossing',center=[x,-extent],half_size=[.22,.28],
            motion=dict(times=[0.,duration,2*duration],offsets=[[0.,0.],[0.,2*extent],[0.,0.]],repeat=True))
    tune=[task('tune_alternating',[wall('wall_1',2.8,.95),wall('wall_2',5.1,-.95)],7.5,98201),
          task('tune_crossing',[crossing(2.5,2.2),wall('wall_1',4.8,.95)],7.2,98202)]
    evaluation=[task('new_alternating',[wall('wall_1',2.8,1.,.95),wall('wall_2',5.2,-1.,.95),
                    wall('wall_3',7.5,.85,.85)],9.8,98301),
                task('new_density',[wall('wall_1',2.5,-.8,.75),wall('wall_2',4.3,1.1,1.05),
                    wall('wall_3',6.2,-1.,.85),wall('wall_4',8.2,.9,1.)],10.8,98302,wide=3.1,yaw=.12)]
    for side in (1,-1):
        suffix='right' if side==1 else 'left'
        evaluation.append(task(f'continuous_crossing_{suffix}',[crossing(2.8),wall('wall_1',5.6,.95)],8.,98310+(side<0),side))
        actor=dict(name='oncoming',center=[7.2,.35],half_size=[.25,.25],
            motion=dict(times=[0.,24.,48.],offsets=[[0.,0.],[-7.2,0.],[0.,0.]],repeat=True))
        evaluation.append(task(f'continuous_oncoming_{suffix}',[actor,wall('wall_1',5.4,-1.2,.85)],8.5,98320+(side<0),side))
    return tune,evaluation


def prepare(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    tuning,evaluation=cases()
    profiles=dict(cv_base=dict(mppi_horizon_steps=40,mppi_samples=384),
        cv_long=dict(mppi_horizon_steps=60,mppi_samples=512),
        cv_progress=dict(mppi_horizon_steps=50,mppi_samples=512,mppi_goal_weight=1.5),
        cv_cautious=dict(mppi_horizon_steps=50,mppi_samples=768,mppi_obstacle_weight=1.5))
    base=asdict(BaselineParameters(route_guidance=True))
    profiles={name:dict(base,**values) for name,values in profiles.items()}
    save_json(folder/'tuning_cases.json',tuning);save_json(folder/'evaluation_cases.json',evaluation)
    save_json(folder/'profiles.json',profiles)
    shutil.copy2('channel_competition/models/motion_direction_candidate.pt',folder/'controller.pt')
    shutil.copy2('channel_competition/models/response.json',folder/'response.json')
    save_json(folder/'protocol.json',dict(platform='Go2',tuning_profiles=4,tuning_cases=2,evaluation_cases=6,
        deadline_s=60.,methods=['mature_v9','astar_dynamic_mppi','astar_dwa'],
        success='Safe obstacle-region traversal; no arrival or stopping requirement.',
        prediction='Last causal position/velocity/size/yaw and age. MPPI compensates age to decision time, then uses constant velocity at each future robot time. No schedule, true state, acceleration or true static/dynamic labels.',
        route='Online A* uses currently estimated boxes only; no future schedule or map of unobserved objects.',
        tuning='Four disclosed horizon/sample/cost configurations on two tuning layouts; retain all results, inspect before choosing. Evaluation layouts are authored development cases, not formal independent validation.',
        neural='Mature motion_direction_candidate.pt, unchanged. This is capability comparison, not equal-training or sample-efficiency comparison.',
        sampling='Same environment seed with separate MPPI random stream. Path-dependent sensor visibility means observed samples need not match.',
        latency='Decision duration reported against 100 ms update period. Computation latency is not injected into physics.',currency_cost=None))
    snapshot(folder)


def run_job(job):
    folder,case,plan,label=job
    row=navigate((folder,case['spec'],case['seed'],plan,None,True))
    row['comparison_method']=label;row['motion_quality']=motion_metrics(row)
    row['encounters']={}
    with np.load(row['source']) as a:
        for obj in case['spec']['objects']:
            if 'motion' not in obj:continue
            i=row['object_names'].index(obj['name']);position=a['object_centers'][:,i]
            distance=np.linalg.norm(a['pose'][:,:2]-position,axis=-1);j=int(distance.argmin())
            lo=max(0,j-1);hi=min(len(position)-1,j+1)
            row['encounters'][obj['name']]=dict(closest_time_s=float(a['time'][j]+.02),
                minimum_center_distance_m=float(distance[j]),
                actor_speed_at_closest_mps=float(np.linalg.norm(position[hi]-position[lo])/((hi-lo)*.02)),
                robot_speed_at_closest_mps=float(a['true_speed_mps'][j]))
    if row['controller_kind']!='neural':
        trace=json.loads(Path(row['controller']['trace']).read_text(encoding='utf-8'))
        ms=np.array([x['decision_ms'] for x in trace])
        row['decision_timing']=dict(mean_ms=float(ms.mean()),p95_ms=float(np.quantile(ms,.95)),
            maximum_ms=float(ms.max()),exceeds_100ms_fraction=float((ms>100.).mean()),
            scope='Controller decision including A*, no injected compute delay; concurrent workers may contend.')
    save_json(Path(row['source']).with_suffix('.json'),row)
    return row


def run(folder,phase,workers=3):
    folder=Path(folder);saved=folder/f'{phase}_episodes.json'
    rows=json.loads(saved.read_text(encoding='utf-8')) if saved.exists() else []
    completed={(r['comparison_method'],r['task']) for r in rows}
    if phase=='tune':
        tasks=json.loads((folder/'tuning_cases.json').read_text(encoding='utf-8'))
        profiles=json.loads((folder/'profiles.json').read_text(encoding='utf-8'))
        methods=[(name,'mppi',p) for name,p in profiles.items()]
    else:
        tasks=json.loads((folder/'evaluation_cases.json').read_text(encoding='utf-8'))
        selected=json.loads((folder/'selected_parameters.json').read_text(encoding='utf-8'))
        methods=[('mature_v9','neural',selected),('astar_dynamic_mppi','mppi',selected),('astar_dwa','dwa',selected)]
        if phase=='ablation':
            tasks=[c for c in tasks if c['spec']['name'] in ('continuous_crossing_right','continuous_oncoming_right')]
            methods=[('astar_frozen_mppi','mppi',dict(selected,mppi_predict_motion=False))]
    jobs=[]
    for label,method,parameters in methods:
        target=folder/phase/label;target.mkdir(parents=True,exist_ok=True)
        for case in tasks:
            if (label,case['spec']['name']) in completed:continue
            plan=protocol();plan.update(deadline_s=60.,controller=method,baseline_parameters=parameters,
                bio_checkpoint=str((folder/'controller.pt').resolve()),sampling_mode='deployment',
                response_calibration=str((folder/'response.json').resolve()))
            jobs.append((target,case,plan,label))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(run_job,jobs):
            rows.append(row);save_json(saved,rows)
            print(row['comparison_method'],row['task'],'safe',row['safe_completed'],'contact',row['collision'],
                'passage_s',row['obstacle_passage_s'],flush=True)
    return rows


def relabel(folder):
    """Apply the user's updated criterion to saved recordings, without reruns."""
    folder=Path(folder)
    plan=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    plan['success']='Safe obstacle-region traversal; no arrival or stopping requirement.'
    plan['criterion_change']='Initial eight tuning episodes ran with goal-marker termination; they were relabelled at the obstacle-passage prefix, without new physics. All subsequent episodes terminate on obstacle-region clearance.'
    save_json(folder/'protocol.json',plan)
    for phase in ('tune','evaluate','ablation'):
        path=folder/f'{phase}_episodes.json'
        if not path.exists():continue
        rows=json.loads(path.read_text(encoding='utf-8'))
        for row in rows:
            if row.get('success_mode')=='obstacle_clearance':continue
            row['historical_goal_outcome']={key:row[key] for key in ('completed','safe_completed','elapsed_s')}
            contact=SimpleNamespace(collided=row['collision'],contact_steps=round(row['collision_contact_seconds']/.001),
                contact_events=row['contact_events'])
            with np.load(row['source']) as a:
                row.update(episode_metrics(a,DynamicCourse(row['spec']),contact,row['reported_complete'],row['elapsed_s'],60.))
            row['motion_quality']=motion_metrics(row)
            save_json(Path(row['source']).with_suffix('.json'),row)
        save_json(path,rows)


def report(folder):
    folder=Path(folder);groups={}
    for phase in ('tune','evaluate','ablation'):
        path=folder/f'{phase}_episodes.json'
        if not path.exists():continue
        rows=json.loads(path.read_text(encoding='utf-8'));summary=[]
        for method in dict.fromkeys(r['comparison_method'] for r in rows):
            selected=[r for r in rows if r['comparison_method']==method];safe=[r for r in selected if r['safe_completed']]
            summary.append(dict(method=method,episodes=len(selected),safe_completed=len(safe),
                collision_free_passage=sum(r['collision_free_completed'] for r in selected),
                actual_contact=sum(r['collision_before_completion'] for r in selected),boundary=sum(r['footprint_boundary_violation'] for r in selected),
                tilt=sum(r['tilt_violation'] for r in selected),
                all_obstacles_passed_without_prior_event=sum(all(r['motion_quality']['safe_prefix_object_passages'].values()) for r in selected),
                mean_safe_passage_time_s=float(np.mean([r['obstacle_passage_s'] for r in safe])) if safe else None,
                mean_deadline_penalized_time_s=float(np.mean([r['obstacle_passage_s'] if r['safe_completed'] else 60. for r in selected]))))
        groups[phase]=dict(episodes=rows,summary=summary)
    rows=[r for group in groups.values() for r in group['episodes']]
    video_folder=folder/'video'
    renders={name:json.loads((video_folder/f'{name}.json').read_text(encoding='utf-8'))
        for name in ('mature_v9','astar_dynamic_mppi','astar_dwa','comparison') if (video_folder/f'{name}.json').exists()}
    result=dict(protocol=json.loads((folder/'protocol.json').read_text(encoding='utf-8')),groups=groups,
        selection=json.loads((folder/'selection.json').read_text(encoding='utf-8')) if (folder/'selection.json').exists() else None,
        illustration=dict(case='continuous_crossing_right',selection='First dynamic evaluation case, selected before inspecting the outcome; all methods and full failure tail retained.',renders=renders),
        costs=dict(physical_episodes=len(rows),simulated_seconds=sum(r['simulated_seconds'] for r in rows),
            worker_wall_seconds=sum(r['wall_seconds'] for r in rows),optimizer_steps=0,
            render_wall_seconds=sum(v['render_wall_seconds'] for v in renders.values()),
            render_physical_reexecutions=0,currency_cost=None))
    timing=folder/'single_worker_timing.json'
    if timing.exists():result['single_worker_timing']=json.loads(timing.read_text(encoding='utf-8'))
    save_json(folder/'comparison.json',result)
    print(json.dumps({k:v['summary'] for k,v in groups.items()}),flush=True)
    return result


def timing(folder):
    """One controller worker on saved causal inputs; no new physical episodes."""
    from channel_competition.classical_navigation import ClassicalNavigator
    folder=Path(folder)
    rows=json.loads((folder/'evaluate_episodes.json').read_text(encoding='utf-8'))
    row=next(r for r in rows if r['comparison_method']=='astar_dynamic_mppi' and r['task']=='continuous_crossing_right')
    trace=json.loads(Path(row['controller']['trace']).read_text(encoding='utf-8'))
    nav=ClassicalNavigator(SimpleNamespace(goal=np.array(row['spec']['goal']),limits=row['spec']['limits']),
        'mppi',row['seed'],json.loads((folder/'selected_parameters.json').read_text(encoding='utf-8')),folder/'response.json')
    errors=[]
    for item in trace:
        step=round(item['time_s']/.02)
        tracks=SimpleNamespace(tracks={name:dict(x=np.array([*b[:2],*b[5:7],0.,0.]),half_size=np.array(b[2:4]),
            yaw=b[4],step=step-round(b[7]/.02)) for name,b in zip(item['object_identities'],item['observed_boxes'])})
        command=nav.command(np.array(item['observed_pose']),np.array(item['measured_twist']),item['heading_variance'],tracks,step)
        errors.append(float(np.max(abs(command-np.array(item['command'])))))
    ms=np.array([item['decision_ms'] for item in nav.trace])
    result=dict(case=row['task'],decisions=len(ms),mean_ms=float(ms.mean()),p95_ms=float(np.quantile(ms,.95)),
        maximum_ms=float(ms.max()),exceeds_100ms_fraction=float((ms>100.).mean()),
        maximum_command_replay_error=max(errors),new_physical_episodes=0,
        scope='One MPPI worker, saved causal observations in original order, including A* and controller logging. Local CPU timing only; no computation-delay injection and no navigation performance rerun.')
    save_json(folder/'single_worker_timing.json',result)
    print(json.dumps(result),flush=True)


def video(folder):
    """Preselected first crossing example, replayed at the same simulation clock."""
    from common.go2.clearance_audit import audit
    from common.go2.simulation_video import render
    from common.go2.comparison_video import compose
    folder=Path(folder);target=folder/'video';target.mkdir(exist_ok=True)
    rows=json.loads((folder/'evaluate_episodes.json').read_text(encoding='utf-8'))
    manifest=[]
    for method,label in (('mature_v9','功能网络｜成熟增益 24'),
                         ('astar_dynamic_mppi','A*＋动态 MPPI'),('astar_dwa','A*＋DWA')):
        row=next(r for r in rows if r['comparison_method']==method and r['task']=='continuous_crossing_right')
        prefix=target/method;source=Path(row['source'])
        audit(source,prefix.with_name(method+'_audit'))
        render(source,prefix.with_suffix('.mp4'),method,prefix.with_name(method+'_audit.npz'))
        manifest.append(dict(source=str(source),video=str(prefix.with_suffix('.mp4')),
            audit=str(prefix.with_name(method+'_audit.npz')),label=label))
    save_json(target/'manifest.json',manifest)
    return compose(target/'manifest.json',target/'comparison.mp4',Path('C:/Windows/Fonts/msyh.ttc'),
        title='持续横穿＋静态墙：足式 Go2 避障比较',
        subtitle='成功＝无碰撞通过障碍区｜终点不计分｜同场景／身体／因果感知｜1 倍速',
        footer='开发场景；网络沿用成熟权重。A* 仅用当前观测。计算延迟未注入物理；较早结束的画面保持。')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','tune','evaluate','ablation','report','relabel','video','timing'))
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.phase=='prepare':prepare(args.output)
    elif args.phase=='report':report(args.output)
    elif args.phase=='relabel':relabel(args.output)
    elif args.phase=='video':video(args.output)
    elif args.phase=='timing':timing(args.output)
    else:run(args.output,args.phase,args.workers)


if __name__=='__main__':main()
