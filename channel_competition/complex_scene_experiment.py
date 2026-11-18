"""Frozen biological navigator on authored complex Go2 development scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np

from common.experiment import save_json
from common.go2.geometry import footprint_boundary_clearance
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_simulation import protocol
from channel_competition.dynamic_mppi_experiment import run_job
from channel_competition.five_method_comparison import crossing, episode_diagnostics


DEFAULT = Path('channel_competition/results/complex_scenes_01')
CHECKPOINT = Path('channel_competition/models/coordinated_motion_candidate.pt')


def cases():
    """Six layout families and their mirrors, authored before evaluation."""
    retained = json.loads(Path('channel_competition/evidence/progressive_motion_01_third_cases.json').read_text(encoding='utf-8'))
    result = []
    for case in retained:
        case = deepcopy(case)
        suffix = 'right' if case['spec']['mirror'] == 1 else 'left'
        case['spec'].update(name=f'long_5s3d_{suffix}', pattern='long_5s3d')
        case['scene_origin'] = 'Retained 27.2 m five-wall/three-mover development layout; new selected weights.'
        result.append(case)

    def wall(index, x, y, half=1.05, yaw=0.):
        return dict(name=f'wall_{index}', center=[x,y], half_size=[.18,half], yaw=yaw)

    walls = [wall(j+1,x,1.1*(-1)**j) for j,x in enumerate([3.,6.2,9.4,12.6,15.8])]
    interleaved = deepcopy(walls)+[crossing(f'crossing_{j+1}',x,speed,phase,(-1)**j,1)
        for j,(x,speed,phase) in enumerate(zip([4.6,10.9,14.2],[.45,.55,.5],[4.,9.,13.]))]
    restart = deepcopy(walls)
    for j,(x,delay) in enumerate(zip([3.9,10.3,14.9],[5.,17.,27.])):
        y = -2.3*(-1)**j
        duration = 4.6/.6
        restart.append(dict(name=f'restart_{j+1}',center=[x,y],half_size=[.22,.28],
            motion=dict(times=[0.,delay,delay+duration,delay+duration+2.,delay+2*duration+2.],
                offsets=[[0.,0.],[0.,0.],[0.,-2*y],[0.,-2*y],[0.,0.]],repeat=True)))
    many = [wall(j+1,x,1.1*(-1)**j) for j,x in enumerate([3.5,7.8,12.5])]
    many += [crossing(f'crossing_{j+1}',x,speed,phase,(-1)**j,1)
        for j,(x,speed,phase) in enumerate(zip([2.,5.,6.4,10.2,14.2],[.4,.6,.45,.55,.5],[1.2,3.7,8.2,5.9,6.5]))]
    oncoming = [wall(j+1,x,1.45*(-1)**j,1.) for j,x in enumerate([3.,5.2,8.,10.2,13.,15.2])]
    for j,(x,length,speed,y) in enumerate([(7.,5.5,.3,.05),(15.8,7.,.35,-.05)]):
        duration = length/speed
        oncoming.append(dict(name=f'oncoming_{j+1}',center=[x,y],half_size=[.25,.25],
            motion=dict(times=[0.,duration,2*duration],offsets=[[0.,0.],[-length,0.],[0.,0.]],repeat=True)))
    slanted = [wall(j+1,x,1.15*(-1)**j,.95,(-1)**j*(.22 if j%3 else .32))
        for j,x in enumerate([2.6,4.6,6.8,8.8,11.,13.,15.2,17.2])]
    families = [('interleaved_5s3d',interleaved,18.5),('restart_5s3d',restart,18.5),
                ('many_3s5d',many,16.5),('oncoming_6s2d',oncoming,18.),('slanted_8s',slanted,19.5)]
    for index,(name,objects,length) in enumerate(families):
        for side in (1,-1):
            mirrored = deepcopy(objects)
            for obj in mirrored:
                obj['center'][1] *= side
                obj['yaw'] = side*obj.get('yaw',0.)
                if 'motion' in obj:
                    for offset in obj['motion']['offsets']:
                        offset[1] *= side
            suffix = 'right' if side == 1 else 'left'
            result.append(dict(seed=100111+10*index+int(side<0),scene_origin='New authored development condition.',
                spec=dict(name=f'{name}_{suffix}',family='mixed' if name!='slanted_8s' else 'static',
                    pattern=name,mirror=side,start=[0.,0.,.12*side],goal=[length,0.,0.],length=length,
                    limits=[-1.3,length+1.3,-3.4,3.4],occlusion=True,objects=mirrored)))
    return result


def prepare(folder,align_start=False):
    folder.mkdir(parents=True,exist_ok=False)
    selected = cases()
    assert len(selected)==12 and all(len(c['spec']['objects'])==8 for c in selected)
    save_json(folder/'cases.json',selected)
    shutil.copy2(CHECKPOINT,folder/'controller.pt')
    save_json(folder/'protocol.json',dict(checkpoint=str(CHECKPOINT),architecture='fly_circuit_v11',
        selected_training='coordinated_learning_01 physical PPO update 4',platform='legged Go2',
        deadline_s=110.,episodes=12,align_start_after_warmup=align_start,
        weights='Frozen for the full evaluation; no gain changes or training.',
        success='Collision-free obstacle-region clearance; map crossing and tilt reported separately. No goal-arrival or stop requirement.',
        scene_selection='Six authored families, both mirrors. Long 5s3d reuses an existing layout; ten other cases were authored before results.',
        sensing='Existing delayed/noisy causal object tracks, eight slots. No future schedules or evaluation truth enter the policy. Rotated-wall occlusion remains the existing axis-aligned sensing approximation.',
        performance='Safe completion times; pre-first-contact/map/tilt motion for failed runs. Whole-episode diagnostics are labelled separately.',
        comparison='Capability exploration, not training improvement or independent publication validation.',
        new_optimizer_steps=0,currency_cost=None))
    snapshot(folder)


def run(folder,workers=4):
    tasks=json.loads((folder/'cases.json').read_text(encoding='utf-8'))
    experiment=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    record=folder/'episodes.json'
    rows=json.loads(record.read_text(encoding='utf-8')) if record.exists() else []
    completed={x['task'] for x in rows}
    jobs=[]
    for case in tasks:
        if case['spec']['name'] in completed:
            continue
        target=folder/'episodes'/case['spec']['name'];target.mkdir(parents=True,exist_ok=True)
        plan=protocol();plan.update(deadline_s=experiment['deadline_s'],
            bio_checkpoint=str((folder/'controller.pt').resolve()),
            align_start_after_warmup=experiment.get('align_start_after_warmup',False))
        jobs.append((target,case,plan,'selected_v11'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run_job,job) for job in jobs]
        for future in as_completed(futures):
            row=future.result();row['episode_diagnostics']=episode_diagnostics(row)
            rows.append(row);save_json(record,rows)
            print(row['task'],'safe',row['safe_completed'],'contact',row['collision'],
                  'map',row['footprint_boundary_violation'],'time',row['elapsed_s'],flush=True)


def event_summary(row):
    """Separate first physical events from conservative obstacle margins."""
    with np.load(row['source']) as a:
        times=a['time']+.02
        events=[dict(kind='actual_contact',time_s=e['physics_time_s'],pair=e['pair']) for e in row['contact_events']]
        boundary=footprint_boundary_clearance(a['pose'],row['spec']['limits'])
        for kind,condition in [('map_crossing',boundary<0.),('tilt',a['tilt']>.35)]:
            indices=np.flatnonzero(condition)
            if len(indices):events.append(dict(kind=kind,time_s=float(times[indices[0]])))
        first=min(events,key=lambda e:e['time_s']) if events else None
        end=float(first['time_s']) if first else row['elapsed_s']
        prefix=times<end if first else times<=end+1e-8
        pose=a['pose'][prefix];speed=a['true_speed_mps'][prefix]
        command=a['command'][prefix]
        direction=np.array(row['spec']['goal'][:2])-row['spec']['start'][:2]
        direction/=np.linalg.norm(direction)
        distance=np.linalg.norm(np.diff(pose[:,:2],axis=0),axis=1)
        return dict(first_event=first,prefix_end_s=end,
            prefix_path_length_m=float(distance.sum()),prefix_mean_actual_speed_mps=float(speed.mean()),
            initial_heading_error_degrees=float(np.degrees(a['heading_error'][0])),
            prefix_heading_mean_absolute_error_degrees=float(np.degrees(abs(a['heading_error'][prefix])).mean()),
            prefix_heading_maximum_absolute_error_degrees=float(np.degrees(abs(a['heading_error'][prefix])).max()),
            last_pre_event_heading_error_degrees=float(np.degrees(a['heading_error'][prefix][-1])),
            last_pre_event_heading_std_degrees=float(np.degrees(np.sqrt(a['heading_variance'][prefix][-1]))),
            prefix_angular_travel_rad=float(abs(np.diff(np.unwrap(pose[:,2]))).sum()),
            prefix_forward_progress_m=float((pose[-1,:2]-row['spec']['start'][:2])@direction),
            last_pre_event_pose=pose[-1].tolist(),last_pre_event_command=command[-1].tolist(),
            last_pre_event_speed_mps=float(speed[-1]),
            scope='All motion metrics above end before the first actual contact, map crossing or tilt; no conservative object-margin event.')


def report(folder):
    rows=json.loads((folder/'episodes.json').read_text(encoding='utf-8'))
    summaries=[]
    for row in rows:
        summaries.append(dict(task=row['task'],pattern=row['pattern'],source=row['source'],
            safe_completed=row['safe_completed'],collision_free_completed=row['collision_free_completed'],
            collision=row['collision'],map_crossing=row['footprint_boundary_violation'],tilt=row['tilt_violation'],
            minimum_footprint_boundary_gap_m=row['min_footprint_boundary_gap_m'],
            completion_time_s=row['completion_time_s'] if row['safe_completed'] else None,
            elapsed_s=row['elapsed_s'],**event_summary(row),
            safe_object_passages=row['motion_quality']['safe_prefix_object_passages'],
            whole_episode_diagnostics=row['episode_diagnostics']))
    result=dict(protocol=json.loads((folder/'protocol.json').read_text(encoding='utf-8')),
        cases=json.loads((folder/'cases.json').read_text(encoding='utf-8')),episodes=summaries,
        totals=dict(episodes=len(rows),safe_completed=sum(r['safe_completed'] for r in rows),
            collision_free_completed=sum(r['collision_free_completed'] for r in rows),
            actual_contact=sum(r['collision'] for r in rows),map_crossing=sum(r['footprint_boundary_violation'] for r in rows),
            tilt=sum(r['tilt_violation'] for r in rows)),
        costs=dict(physical_episodes=len(rows),simulated_seconds=sum(r['simulated_seconds'] for r in rows),
            worker_wall_seconds=sum(r['wall_seconds'] for r in rows),new_optimizer_steps=0,hardware_runs=0,currency_cost=None))
    save_json(folder/'summary.json',result)
    for row in sorted(summaries,key=lambda r:r['task']):
        print(row['task'],row['safe_completed'],row['first_event'],'passed',sum(row['safe_object_passages'].values()),
              'mean_speed',round(row['prefix_mean_actual_speed_mps'],3),flush=True)
    print(result['totals'],flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['prepare','run','report'])
    p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--align-start',action='store_true',
        help='During prepare, record a physical XY/yaw reset after body warmup; used by subsequent run.')
    a=p.parse_args()
    if a.command=='prepare':prepare(a.output,a.align_start)
    elif a.command=='run':run(a.output,a.workers)
    else:report(a.output)


if __name__=='__main__':main()
