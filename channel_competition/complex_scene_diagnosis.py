"""Pre-event sensory and neural replay for the frozen complex-scene experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common.experiment import save_json
from common.go2.world import DynamicCourse
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.complex_scene_experiment import DEFAULT, event_summary


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def angle(vector):
    return float(np.degrees(np.arctan2(vector[1],vector[0])))


def observation_detail(record,course,target):
    ego=np.asarray(record['observation']);objects=np.asarray(record['objects'])
    yaw=np.arctan2(ego[2],ego[3]);c,s=np.cos(yaw),np.sin(yaw)
    rotation=np.array([[c,-s],[s,c]])
    position=course.goal[:2]-rotation@(.1*np.sinh(3*ego[:2]))
    now=record['time_s'];centers=course.object_centers(now)
    true_velocity=(course.object_centers(now+.02)-course.object_centers(max(0.,now-.02)))/(.04 if now>=.02 else .02)
    details=[]
    for j,name in enumerate(record['object_identities']):
        item=objects[j];k=[o['name'] for o in course.objects].index(name)
        raw=position+rotation@(item[:2]*4.);velocity=rotation@(item[2:4]*1.2);age=item[5]*2.
        details.append(dict(name=name,relative_body_m=(item[:2]*4.).tolist(),age_s=float(age),
            estimated_velocity_world_mps=velocity.tolist(),true_velocity_world_mps=true_velocity[k].tolist(),
            velocity_error_mps=float(np.linalg.norm(velocity-true_velocity[k])),
            raw_center_error_m=float(np.linalg.norm(raw-centers[k])),
            age_compensated_center_error_m=float(np.linalg.norm(raw+age*velocity-centers[k])),
            motion_reliability=float(record['motion_reliability'][j])))
    return dict(estimated_pose=[*position.tolist(),float(yaw)],
        center_boundary_distances_m=(ego[9:13]*[3.,3.,10.,10.]).tolist(),
        tracked_count=len(details),target=next((x for x in details if x['name']==target),None),objects=details)


def diagnose(folder):
    torch.set_num_threads(1)
    model=model_from_checkpoint(torch.load(folder/'controller.pt',map_location='cpu',weights_only=False)).eval()
    rows=read(folder/'episodes.json');results=[];maximum_error=0.
    with torch.inference_mode():
        for row in rows:
            if row['safe_completed']:continue
            trace=read(row['controller']['trace']);description=event_summary(row)
            event=description['first_event'];end=event['time_s'] if event else row['elapsed_s']
            course=DynamicCourse(row['spec']);names=[o['name'] for o in course.objects]
            target=next((name for name in event.get('pair',[]) if name in names),None) if event else None
            prefix=[x for x in trace if x['time_s']<end]
            window=[x for x in prefix if x['time_s']>=end-3.]
            goal_angles=np.array([np.arctan2(x['local_goal_direction'][1],x['local_goal_direction'][0])+
                np.arctan2(x['observation'][2],x['observation'][3]) for x in window])
            commands=np.array([x['command'] for x in window]);turns=commands[:,1];significant=turns[abs(turns)>.1]
            presence=[x['time_s'] for x in prefix if target in x['object_identities']] if target else []
            details=[observation_detail(x,course,target) for x in window]
            target_records=[x['target'] for x in details if x['target'] is not None]
            diagnostics=dict(task=row['task'],collision_free_completed=row['collision_free_completed'],
                first_event=event,diagnostic_window_s=[float(window[0]['time_s']),float(window[-1]['time_s'])],
                first_target_seen_s=presence[0] if presence else None,
                target_present_fraction=float(len(target_records)/len(window)) if target else None,
                maximum_present_slots=max(len(x['object_identities']) for x in prefix),
                target_mean_velocity_error_mps=float(np.mean([x['velocity_error_mps'] for x in target_records])) if target_records else None,
                target_mean_age_s=float(np.mean([x['age_s'] for x in target_records])) if target_records else None,
                target_mean_raw_center_error_m=float(np.mean([x['raw_center_error_m'] for x in target_records])) if target_records else None,
                target_mean_age_compensated_center_error_m=float(np.mean([x['age_compensated_center_error_m'] for x in target_records])) if target_records else None,
                world_goal_jumps_over_60_degrees=int((abs(np.diff(np.unwrap(goal_angles)))>np.pi/3).sum()),
                turn_reversals_deadzone_01=int((significant[1:]*significant[:-1]<0).sum()),
                command_forward_range_mps=[float(commands[:,0].min()),float(commands[:,0].max())],
                snapshots=[])
            for offset in (2.,.6,.1):
                i=max(j for j,x in enumerate(trace) if x['time_s']<=end-offset)
                record=trace[i];previous=trace[i-1]
                ego=torch.tensor([record['observation']]);objects=torch.tensor([record['objects']])
                state=tuple(torch.tensor([previous[k]]) for k in ('fast','adaptation','sustained','intent')) if i else model.initial(1)
                intention=torch.tensor([record['intent']])
                def replay(intent=intention,items=objects):
                    mean,_,_,neural=model.policy(ego,items,state,with_value=False,intent=intent)
                    command=model.motor_command(mean,neural)[0].tolist()
                    transient=(F.softplus(model.raw_turn[0])*(neural['transient'][:,0]-neural['transient'][:,1])).mean()
                    sustained=(F.softplus(model.raw_turn[1])*(neural['sustained'][:,0]-neural['sustained'][:,1])).mean()
                    return dict(command=command,local_goal_degrees=angle(neural['local_goal_direction'][0].numpy()),
                        transient_turn_latent=float(transient),sustained_turn_latent=float(sustained),
                        anticipated_brake=neural['anticipated_brake'][0].tolist(),
                        motor_inhibition=neural['sampled_motor_inhibition'][0].tolist())
                original=replay();error=float(np.max(abs(np.array(original['command'])-record['command'])))
                maximum_error=max(maximum_error,error)
                gain=model.raw_motion_goal.clone();model.raw_motion_goal.fill_(-30.)
                motion_off=replay();model.raw_motion_goal.copy_(gain)
                held=replay(intent=state[-1])
                target_zero=None
                if target in record['object_identities']:
                    modified=objects.clone();modified[:,record['object_identities'].index(target),2:4]=0.
                    target_zero=replay(items=modified)
                diagnostics['snapshots'].append(dict(time_s=record['time_s'],replay_error=error,
                    sensing=observation_detail(record,course,target),original=original,
                    motion_projection_off=motion_off,previous_intent_held=held,target_velocity_zero=target_zero,
                    recorded={k:record[k] for k in ('intent','intent_refresh','intent_update','effective_goal_projection',
                        'obstacle_projection','body_projection','fast_input','slow_input','local_goal_hazard','directional_brake')}))
            results.append(diagnostics)
    if maximum_error>1e-5:raise ValueError(f'Pre-event replay mismatch: {maximum_error}')
    result=dict(scope='Saved causal inputs and pre-choice recurrent states; single-step interventions do not prove closed-loop repair.',
        checkpoint=str(folder/'controller.pt'),maximum_command_replay_error=maximum_error,
        sampled_snapshots=sum(len(x['snapshots']) for x in results),episodes=results,
        new_physical_episodes=0,new_optimizer_steps=0)
    save_json(folder/'diagnosis.json',result)
    for x in results:
        print(x['task'],'event',x['first_event'],'seen',x['target_present_fraction'],'velocity_error',x['target_mean_velocity_error_mps'],
              'jumps',x['world_goal_jumps_over_60_degrees'],'reversals',x['turn_reversals_deadzone_01'],flush=True)
        for point in x['snapshots']:
            print(' ',point['time_s'],'goal',round(point['original']['local_goal_degrees'],1),
                'command',[round(v,3) for v in point['original']['command']],
                'motion_off',[round(v,3) for v in point['motion_projection_off']['command']],
                'held',[round(v,3) for v in point['previous_intent_held']['command']],flush=True)
    print('maximum replay error',maximum_error,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEFAULT)
    diagnose(p.parse_args().output)
