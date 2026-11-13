"""Causal replay and per-obstacle rejection attribution, without physics reruns."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from common.experiment import save_json
from common.go2w.navigation import DT, wrap
from common.go2w.coordination_task import FOOTPRINT
from common.go2w.dynamic_navigation import DynamicCourse
from common.go2w.dynamic_continuation import ContinuationNavigator, ContinuationParameters
from common.go2w.dynamic_sensing import ObstacleTracks


def object_clearance(paths, forecast, variance, bounded):
    """Time x candidate clearance using the same footprint as the controller."""
    forward=np.stack([np.cos(paths[...,2]),np.sin(paths[...,2])],axis=-1)
    side=np.stack([-forward[...,1],forward[...,0]],axis=-1)
    delta=forecast['centers'][:len(paths),None]-paths[...,:2]
    local=np.stack([(delta*forward).sum(-1),(delta*side).sum(-1)],axis=-1)
    distance=np.linalg.norm(np.maximum(abs(local)-FOOTPRINT,0.),axis=-1)
    radius=forecast['radius'][:len(paths),None] if bounded else forecast['physical_radius']
    return distance-radius-np.linalg.norm(FOOTPRINT)*np.sin(min(.5,2*np.sqrt(variance)))


def rejection_records(nav, variance):
    d=nav.diagnostics; n=len(d['speeds']); near=d['times']<=nav.p.trusted_s+1e-9
    rows=[dict(candidate=i,speed=float(d['speeds'][i]),departure_step=int(d['departure'][i]),
               selected=i==d['selected'],feasible=bool(d['feasible'][i]),rejected_by=[])
          for i in range(n)]
    for forecast in d['forecasts']:
        nominal=object_clearance(d['paths'][1:],forecast,variance,False)
        bounded=object_clearance(d['paths'][1:],forecast,variance,True)
        for i,row in enumerate(rows):
            if i==d['selected']:
                row.setdefault('future_nominal',[]).append(dict(obstacle=forecast['identity'],
                    minimum_m=float(nominal[:,i].min()),time_s=float(d['times'][np.argmin(nominal[:,i])]),
                    backup_endpoint=d['backup']['paths'][-1,3*i+int(d['backup_kind'][i])].tolist()))
            for kind,clear in [('nominal_path',nominal),('confidence_boundary',bounded)]:
                hits=np.flatnonzero(near&(clear[:,i]<nav.p.margin_m))
                if len(hits) and (kind=='nominal_path' or not np.any(near&(nominal[:,i]<nav.p.margin_m))):
                    k=int(hits[0]);row['rejected_by'].append(dict(condition=kind,obstacle=forecast['identity'],
                        prediction_s=float(d['times'][k]),clearance_m=float(clear[k,i])))
        backup=d['backup']; count=len(backup['paths'])
        clear=object_clearance(backup['paths'],forecast,variance,True).reshape(count,n,3)
        for i,row in enumerate(rows):
            if d['backup_safe'][i]:continue
            for action in range(3):
                hits=np.flatnonzero(clear[:,i,action]<nav.p.margin_m)
                if len(hits):
                    k=int(hits[0]);row['rejected_by'].append(dict(condition='backup',action=action,
                        obstacle=forecast['identity'],prediction_s=float(d['times'][k]),clearance_m=float(clear[k,i,action])))
    for i,row in enumerate(rows):
        if not d['backup_safe'][i]:
            for action in range(3):
                j=3*i+action
                if not d['backup']['stopping_place'][j]:
                    row['rejected_by'].append(dict(condition='terminal_stopping_place',action=action))
                if not d['backup']['stopped'][j]:
                    row['rejected_by'].append(dict(condition='terminal_speed',action=action))
        if not np.isfinite(d['cost'][i]):row['rejected_by'].append(dict(condition='route_field'))
    return rows


def replay(source, destination, legacy_tracks=None):
    source=Path(source);a=np.load(source)
    row=json.loads(source.with_suffix('.json').read_text(encoding='utf8'))
    plan=json.loads((source.parent/'protocol.json').read_text(encoding='utf8'))['plan']
    steering=plan['methods'][row['method']]['steering']
    course=DynamicCourse(row['spec']);nav=ContinuationNavigator(course,steering,ContinuationParameters(**plan['continuation']))
    track_class=ObstacleTracks
    if legacy_tracks is not None:
        import importlib.util
        module_spec=importlib.util.spec_from_file_location('legacy_obstacle_tracks',legacy_tracks)
        module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
        track_class=module.ObstacleTracks
    nav.audit=True;tracks=track_class(jerk_std=plan['track_jerk_std'])
    indices={int(round(t/DT)):i for i,t in enumerate(a['time'])}
    history={s:(a['observed_pose'][i],a['heading_variance'][i]) for s,i in indices.items()}
    # Before localization arrives the actual interface uses XY=0 and integrated gyro.
    yaw=0.
    for s in range(min(indices)):
        yaw=wrap(yaw+DT*a['sensor_replay'][s,1]);history[s]=(np.r_[0.,0.,yaw],plan['estimator']['initial_heading_std']**2)
    starts=np.flatnonzero(np.diff(np.r_[False,a['recovery']].astype(int))==1)
    collision=np.flatnonzero(a['clearance']<.05)
    end=min(12.,float(a['time'][collision[0]]+1.) if len(collision) else 12.)
    windows=[(max(0.,float(a['time'][i])-1.5),float(a['time'][i])+1.) for i in starts if a['time'][i]<end]
    records=[]; comparisons=[];matches=[]
    for step in range(round(end/DT)+1):
        detected=a['obstacle_replay'][a['obstacle_replay'][:,0]==step]
        frames=[dict(step=int(stamp),detections=[dict(identity=('crossing','occupying')[int(r[2])],
                    relative=r[3:5],radius=r[5]) for r in detected[detected[:,1]==stamp]])
                for stamp in np.unique(detected[:,1])]
        tracks.update(frames,history)
        if step not in indices:continue
        i=indices[step];pose=a['observed_pose'][i];var=float(a['heading_variance'][i])
        command=nav.command(pose,a['measured'][i],var,tracks,step)
        if step%nav.p.replan_steps:continue
        matches.append(dict(time_s=step*DT,feasible=nav.last['feasible']==int(a['feasible_candidates'][i]),
                            command_error=float(np.max(abs(command-a['desired'][i])))))
        if not any(lo<=step*DT<=hi for lo,hi in windows):continue
        candidates=rejection_records(nav,var)
        counts=Counter((reason['condition'],reason.get('obstacle','none'))
            for c in candidates for reason in c['rejected_by'])
        records.append(dict(time_s=step*DT,pose=pose.tolist(),feasible=nav.last['feasible'],
            selected=nav.diagnostics['selected'],recovery=nav.recovery,backup=nav.last['backup_available'],
            rejection_counts={':'.join(k):v for k,v in counts.items()},candidates=candidates))
        prediction=nav.forecasts(tracks,step,[.3,.6,1.2])
        # Compare in the current estimated frame, removing its common yaw offset.
        true_start=a['pose'][i-1] if i else a['pose'][i]
        shift=wrap(pose[2]-true_start[2]);c,s=np.cos(shift),np.sin(shift);rotation=np.array([[c,-s],[s,c]])
        for f in prediction:
            actor=('crossing','occupying').index(f['identity'])
            for k,horizon in enumerate((.3,.6,1.2)):
                j=indices.get(step+round(horizon/DT)-1)
                if j is None:continue
                actual=pose[:2]+rotation@(a['actor_centers'][j,actor]-true_start[:2])
                comparisons.append(dict(time_s=step*DT,obstacle=f['identity'],horizon_s=horizon,
                    prediction=f['centers'][k].tolist(),actual_in_observed_frame=actual.tolist(),
                    error_m=float(np.linalg.norm(f['centers'][k]-actual)),
                    uncertainty_m=float(f['radius'][k]-f['physical_radius'])))
        # Roll out recorded commands: this isolates response prediction from later replans.
        predicted=pose.copy();velocity=a['measured'][i].copy()
        for k in range(1,61):
            j=indices.get(step+k-1)
            if j is None:break
            velocity+=(1-np.exp(-DT/nav.p.response_s))*(a['desired'][j]-velocity)
            predicted[2]=wrap(predicted[2]+DT*velocity[1]);predicted[:2]+=DT*velocity[0]*np.array([np.cos(predicted[2]),np.sin(predicted[2])])
            if k in (15,30,60):
                actual=pose[:2]+rotation@(a['pose'][j,:2]-true_start[:2])
                comparisons.append(dict(time_s=step*DT,obstacle='robot_response',horizon_s=k*DT,
                    error_m=float(np.linalg.norm(predicted[:2]-actual)),
                    yaw_error_rad=float(wrap(predicted[2]-a['pose'][j,2]-shift))))
    summary=dict(source=str(source),physical_episodes=0,replay_plans=len(matches),
        feasible_count_matches=sum(m['feasible'] for m in matches),
        maximum_command_difference=max(m['command_error'] for m in matches),
        recovery_starts_s=a['time'][starts].tolist(),windows=records,prediction_comparisons=comparisons)
    save_json(destination,summary)
    print(source.stem,'replay',summary['feasible_count_matches'],'/',len(matches),
          'command difference',summary['maximum_command_difference'],flush=True)
    for record in records:
        if record['recovery'] or any(abs(record['time_s']-a['time'][i]+.1)<.001 for i in starts):
            print(round(record['time_s'],2),record['feasible'],record['rejection_counts'],flush=True)
    for obj in ('crossing','occupying','robot_response'):
        for h in (.3,.6,1.2):
            group=[c for c in comparisons if c['obstacle']==obj and c['horizon_s']==h]
            if group:print(obj,h,'error p50/p95',np.quantile([c['error_m'] for c in group],[.5,.95]).round(3).tolist(),
                'coverage',round(np.mean([c['error_m']<=c['uncertainty_m'] for c in group]),3) if obj!='robot_response' else '',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--legacy-tracks',type=Path)
    args=parser.parse_args();replay(args.source,args.output,args.legacy_tracks)
