"""Staged repairs on the saved complex-scene failures and retained successes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from common.experiment import save_json
from common.go2.heading import HeadingEstimator, HeadingParameters
from common.go2.localization import wrap
from common.go2.motion_heading import MotionHeading, CourseParameters
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_simulation import protocol
from channel_competition.complex_scene_experiment import event_summary
from channel_competition.dynamic_mppi_experiment import run_job
from channel_competition.five_method_comparison import episode_diagnostics


DEFAULT = Path('channel_competition/results/complex_repair_01')
PREVIOUS = Path('channel_competition/results/complex_scenes_01')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=False)
    shutil.copy2(PREVIOUS/'controller.pt',folder/'controller.pt')
    save_json(folder/'cases.json',read(PREVIOUS/'cases.json'))
    save_json(folder/'retention_cases.json',read(Path('channel_competition/results/coordinated_learning_01/full_cases.json')))
    plan=protocol()
    plan.update(deadline_s=110.,align_start_after_warmup=True,
        bio_checkpoint=str((folder/'controller.pt').resolve()))
    plan['motion_heading']['turn_gate']='excursion'
    save_json(folder/'protocol.json',plan)
    save_json(folder/'scope.json',dict(
        baseline=str(PREVIOUS/'aligned_start/episodes.json'),
        goal='Repair identified sensing and neural competition failures, then retest unchanged original cases.',
        sequence='Saved-sensor heading replay, closed-loop perception check, then isolated neural changes and retained successes.',
        authority='Causal sensing and full neural navigation; no true heading, future schedules, route planner or action veto.',
        evaluation='Only obstacle-region traversal counts. Actual contact, map crossing and tilt are separate; arrival is irrelevant.',
        currency_cost=None))
    snapshot(folder)


def replay_heading(folder):
    """Compare heading gates on identical saved sensors, without rerunning physics."""
    rows=read(PREVIOUS/'aligned_start/episodes.json')
    plan=read(folder/'protocol.json');results=[]
    for row in rows:
        if row['task'] not in ('long_5s3d_right','interleaved_5s3d_left'):
            continue
        with np.load(row['source']) as a:
            indices={t:i for i,t in enumerate(np.rint(a['time']/.02).astype(int))}
            truth=wrap(a['heading']-a['heading_error'])
            prefix=a['time']<event_summary(row)['prefix_end_s']
            variants={};traces={}
            for name in ('instantaneous','excursion'):
                estimator=HeadingEstimator(HeadingParameters(**plan['estimator']),row['spec']['start'][2])
                parameters=dict(plan['motion_heading'],turn_gate=name)
                motion=MotionHeading(CourseParameters(**parameters))
                previous=np.zeros(2);headings=[];variances=[]
                for sensor in a['sensor_replay']:
                    step=int(sensor[0]);stamp=int(sensor[2]);gyro=sensor[1]
                    position=sensor[5:7] if np.isfinite(sensor[5:7]).all() else None
                    packets=[] if stamp<0 else [dict(step=stamp,observations=[
                        dict(identity=identity,bearing=float(value))
                        for identity,value in zip(('tag17','tag42'),sensor[3:5]) if np.isfinite(value)])]
                    estimator.update(gyro,packets,step,position,sensor[7:9])
                    motion.update(estimator,gyro,position,previous,step)
                    if step in indices:
                        i=indices[step];headings.append(estimator.heading)
                        variances.append(estimator.covariance[0,0]);previous=a['command'][i]
                headings=np.asarray(headings);errors=np.degrees(wrap(headings-truth))
                replay_error=float(abs(wrap(headings-a['heading'])).max()) if name=='instantaneous' else None
                if replay_error is not None:assert replay_error<1e-8
                variants[name]=dict(prefix_heading_mae_degrees=float(abs(errors[prefix]).mean()),
                    prefix_heading_max_degrees=float(abs(errors[prefix]).max()),
                    last_prefix_heading_error_degrees=float(errors[prefix][-1]),
                    accepted_course_updates=motion.accepted,innovation_rejections=motion.rejected,
                    original_replay_error_radians=replay_error)
                traces[name+'_error_degrees']=errors
                traces[name+'_std_degrees']=np.degrees(np.sqrt(variances))
            np.savez_compressed(folder/(row['task']+'_heading.npz'),time=a['time'],**traces)
            results.append(dict(task=row['task'],variants=variants))
            print(results[-1],flush=True)
    save_json(folder/'heading_replay.json',dict(episodes=results,new_physical_episodes=0,
        limitation='Alternative estimators share the recorded path; improvements require subsequent closed-loop verification.'))


def run(folder,stage,names,checkpoint=None,workers=4,course_gate='excursion',heading_cue='landmarks'):
    """A named stage records one checkpoint/protocol and explicit case selection."""
    out=folder/stage;out.mkdir(parents=True,exist_ok=True)
    tasks=read(folder/'cases.json')+read(folder/'retention_cases.json')
    chosen=[c for c in tasks if c['spec']['name'] in names]
    assert len(chosen)==len(names),names
    plan=deepcopy(read(folder/'protocol.json'))
    plan['motion_heading']['turn_gate']=course_gate
    if heading_cue=='object_axis':
        plan.update(heading_cue='object_axis',use_course_heading=False)
        plan['estimator'].update(geometry=False,mapping_walk=0.,maximum_contexts=1)
    if checkpoint is not None:plan['bio_checkpoint']=str(Path(checkpoint).resolve())
    record=out/'episodes.json'
    rows=read(record) if record.exists() else []
    completed={r['task'] for r in rows}
    save_json(out/'protocol.json',plan);save_json(out/'cases.json',chosen)
    if not (out/'source').exists():snapshot(out)
    jobs=[]
    for case in chosen:
        if case['spec']['name'] in completed:continue
        target=out/case['spec']['name'];target.mkdir(exist_ok=True)
        jobs.append((target,case,plan,stage))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run_job,job) for job in jobs]
        for future in as_completed(futures):
            row=future.result();row['episode_diagnostics']=episode_diagnostics(row)
            rows.append(row);save_json(record,rows)
            print(stage,row['task'],row['safe_completed'],row['collision'],row['elapsed_s'],flush=True)
    compact=[]
    for row in rows:
        compact.append(dict(task=row['task'],source=row['source'],safe_completed=row['safe_completed'],
            collision_free_completed=row['collision_free_completed'],collision=row['collision'],
            map_crossing=row['footprint_boundary_violation'],tilt=row['tilt_violation'],
            elapsed_s=row['elapsed_s'],**event_summary(row)))
    summary=dict(episodes=compact,totals=dict(episodes=len(rows),safe_completed=sum(x['safe_completed'] for x in rows),
        collision_free_completed=sum(x['collision_free_completed'] for x in rows),actual_contact=sum(x['collision'] for x in rows),
        map_crossing=sum(x['footprint_boundary_violation'] for x in rows),tilt=sum(x['tilt_violation'] for x in rows)))
    save_json(out/'summary.json',summary)
    print(summary['totals'],flush=True)
    return rows


def calibrate(folder,workers=4):
    """Bounded offline search of eight shared neural gains, never online control."""
    out=folder/'gain_calibration';out.mkdir(exist_ok=False)
    names=['interleaved_5s3d_left','many_3s5d_right','many_3s5d_left','five_mixed_normal_right']
    tasks=[c for c in read(folder/'cases.json')+read(folder/'retention_cases.json') if c['spec']['name'] in names]
    groups=[['raw_goal_drive'],['raw_avoid_excitation','raw_avoid_inhibition'],['raw_turn'],
        ['raw_motion_goal'],['raw_local_hazard'],['raw_brake'],['raw_body_extent'],['raw_local_spread']]
    initial=torch.load(folder/'choice.pt',map_location='cpu',weights_only=False)
    plan=deepcopy(read(folder/'protocol.json'))
    plan.update(heading_cue='object_axis',use_course_heading=False,stop_on_contact=True)
    plan['estimator'].update(geometry=False,mapping_walk=0.,maximum_contexts=1)
    save_json(out/'protocol.json',dict(plan=plan,cases=tasks,groups=groups,rounds=3,candidates_per_round=6,
        seed=111317,initial=str(folder/'choice.pt'),
        objective='Mean 5*safe completion + pre-event normalized forward progress - 2*contact - .8*map crossing - .003*pre-event seconds.',
        scope='Development calibration of existing neural gains. No gradient steps, teacher actions or online optimization. These four cases become calibration conditions.'))
    snapshot(out)
    rng=np.random.default_rng(111317);mean=np.zeros(len(groups));std=np.array([.4,.4,.35,.4,.35,.35,.15,.25])
    results=[];rows=[]
    for generation in range(3):
        candidates=[];jobs=[]
        for number in range(6):
            values=np.clip(rng.normal(mean,std),-1.2,1.2)
            label=f'r{generation+1:02d}_c{number+1:02d}';target=out/label;target.mkdir()
            data=deepcopy(initial)
            for keys,amount in zip(groups,values):
                for key in keys:
                    positive=torch.nn.functional.softplus(data['model'][key])*float(np.exp(amount))
                    data['model'][key]=torch.log(torch.expm1(positive))
            data['repair']['gain_calibration']=dict(groups=groups,log_multipliers=values.tolist())
            checkpoint=target/'controller.pt';torch.save(data,checkpoint)
            candidate=dict(label=label,checkpoint=str(checkpoint),log_multipliers=values.tolist(),episodes=[])
            candidates.append(candidate)
            candidate_plan=dict(plan,bio_checkpoint=str(checkpoint.resolve()))
            for case in tasks:
                path=target/case['spec']['name'];path.mkdir()
                jobs.append((path,case,candidate_plan,label))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(run_job,job) for job in jobs]
            for future in as_completed(futures):
                row=future.result();rows.append(row);save_json(out/'episodes.json',rows)
                info=event_summary(row)
                length=np.linalg.norm(np.array(row['spec']['goal'][:2])-row['spec']['start'][:2])
                score=(5*row['safe_completed']+max(0.,info['prefix_forward_progress_m'])/length
                    -2*row['collision']-.8*row['footprint_boundary_violation']-.003*info['prefix_end_s'])
                candidate=next(x for x in candidates if x['label']==row['comparison_method'])
                candidate['episodes'].append(dict(task=row['task'],score=score,safe_completed=row['safe_completed'],
                    first_event=info['first_event'],elapsed_s=row['elapsed_s']))
        for candidate in candidates:
            candidate['score']=float(np.mean([x['score'] for x in candidate['episodes']]))
            candidate['safe_completed']=sum(x['safe_completed'] for x in candidate['episodes'])
        results.extend(candidates);results.sort(key=lambda x:x['score'],reverse=True)
        save_json(out/'candidates.json',results)
        elite=np.array([x['log_multipliers'] for x in results[:3]])
        mean=.3*mean+.7*elite.mean(0);std=np.maximum(.12,.5*std+.5*elite.std(0))
        save_json(out/'progress.json',dict(generation=generation+1,mean=mean.tolist(),std=std.tolist(),best=results[0]))
        print('calibration round',generation+1,'best',results[0]['label'],results[0]['safe_completed'],results[0]['score'],flush=True)
    shutil.copy2(results[0]['checkpoint'],folder/'calibrated.pt')
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=('prepare','replay','run','calibrate'))
    p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--stage',default='heading')
    p.add_argument('--cases',nargs='+')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--course-gate',choices=('instantaneous','excursion'),default='excursion')
    p.add_argument('--heading-cue',choices=('landmarks','object_axis'),default='landmarks')
    a=p.parse_args()
    if a.command=='prepare':prepare(a.output)
    elif a.command=='replay':replay_heading(a.output)
    elif a.command=='calibrate':calibrate(a.output,a.workers)
    else:run(a.output,a.stage,a.cases,a.checkpoint,a.workers,a.course_gate,a.heading_cue)


if __name__=='__main__':main()
