"""Continuous turn/brake/restart screening with ordinary arbitration baselines."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from common.experiment import nondominated, save_json
from channel_competition.arbitration import ArbitrationAdapter, ArbitrationParameters
from common.go2w.base import Go2WBase
from common.go2w.coordination_task import WorldEvents
from common.go2w.navigation import DT, Localization, SensorConfig, TerminalPathTracker, LocalModule, sensor_reading, wrap
from common.go2w.sensory_interface import Proprioception

HERE = Path(__file__).parent
METHODS = ('sum', 'priority', 'hysteresis', 'allocate')


def route(spec):
    duration = 17.6; n = round(duration/DT)
    poses = np.zeros((n+1, 3)); twists = np.zeros((n, 2)); phases = []
    for i in range(n):
        t = i*DT
        if t < .8: phase, v, w = 'stand', 0., 0.
        elif t < 4.: phase, v, w = 'forward', .45, 0.
        elif t < 6.: phase, v, w = 'left', .35, .55
        elif t < 7.2:
            scale = (7.2-t)/1.2; phase, v, w = 'brake_turn', .35*scale, .55*scale
        elif t < 9.2: phase, v, w = 'stop1', 0., 0.
        elif t < 11.2: phase, v, w = 'restart_right', .35, -.55
        elif t < 14.4: phase, v, w = 's_curve', .4, .4*np.sin(2*np.pi*(t-11.2)/3.2)
        elif t < 15.6: phase, v, w = 'final_brake', .4*(15.6-t)/1.2, 0.
        else: phase, v, w = 'stop2', 0., 0.
        v *= spec.get('speed_scale', 1.); w *= spec.get('mirror', 1.)
        twists[i] = v, w; phases.append(phase); yaw = poses[i, 2]
        delta = v/w*np.array([np.sin(yaw+w*DT)-np.sin(yaw), np.cos(yaw)-np.cos(yaw+w*DT)]) if abs(w)>1e-10 else DT*v*np.array([np.cos(yaw),np.sin(yaw)])
        poses[i+1, :2] = poses[i, :2]+delta; poses[i+1, 2] = wrap(yaw+w*DT)
    return poses, twists, phases


def protocol():
    dry = dict(name='dry', mu=.8, events=[])
    wet = dict(name='brake_slip', mu=.8, events=[dict(kind='slip', onset=5.9, duration=.9, value=.12)])
    validation = []
    for name, mirror, speed, onset, duration in [('mirror', -1., .9, 6.2, 1.2), ('fast', 1., 1.1, 9.3, .7)]:
        for slip in (False, True):
            validation.append(dict(name=name+('_slip' if slip else '_dry'), mu=.8, mirror=mirror, speed_scale=speed,
                events=[dict(kind='slip', onset=onset, duration=duration, value=.16)] if slip else []))
    return dict(development=[dry,wet], development_seeds=[901], validation=validation, validation_seeds=[911,912],
        deadline_s=45.,
        task='Continuous forward turn, braking while turning, stop, opposite-turn restart, S curve and stop. Open flat workspace; no obstacle-avoidance or manipulation claim. Stops hold the reference until the shared terminal tracker settles.',
        channels='Common speed correction, differential steering correction and encoder/body-mismatch correction compete for the same bounded wheel offsets. Mismatch is an engineering proxy, not a measured slip label.',
        fairness='All methods share terminal tracker, PI, external-localization assumption, delayed proprioception, pretrained policy, +/-3 rad/s offsets and 15 rad/s2 slew. Methods may reduce traction gain to zero.',
        calibration='3 tracking gains x 3 traction gains per family; priority/hysteresis/allocation also use matched threshold coverage. Small screening design, not exhaustive optimization.',
        selection='Maximize development completion count, then retain tracking/stop-motion/tilt Pareto extrema per family. No validation selection.',
        metrics='Tracking RMSE on moving reference; total true movement during stop windows includes repositioning; maximum tilt, final pose errors, actual contact slip, command opposition/saturation and latch transitions retained separately.',
        information='Controllers receive current task reference, delayed estimated pose/twist and encoder/IMU only. Friction, event identity/time and evaluation body velocity stay in the simulator/evaluator.',
        pretrained='Existing rl_sar Go2-W policy used without retraining; its original training cost remains unknown. No biological candidate is evaluated in this screening stage.',
        sensor=asdict(SensorConfig()),
        cost='Includes standing initialization, all failed runs and all calibration candidates; no neural gradient updates.')


def configuration(method, label, gain=.6, sensory=.25, threshold=2.5):
    return dict(method=method, label=label, parameters=asdict(ArbitrationParameters(gain,sensory,threshold)))


def designs():
    return [configuration(method,f'g{i}{j}',gain,sensory,[1.,2.5,4.][(i+j+2)%3])
        for method in METHODS for i,gain in enumerate((.3,.6,1.)) for j,sensory in enumerate((0.,.25,.6))]


def run(job):
    folder, item, spec, seed = job
    started = time.perf_counter()
    base = Go2WBase(); base.set_friction(spec['mu']); base.prepare(seed)
    poses, twists, phases = route(spec)
    localization, proprio = Localization(SensorConfig(), seed), Proprioception(seed)
    tracker, pi = TerminalPathTracker(), LocalModule('pi')
    adapter = ArbitrationAdapter(item['method'], ArbitrationParameters(**item['parameters']))
    world = WorldEvents(spec); index = 0; aligned = False; done = False; upright = True
    log = {key:[] for key in ('time','reference_time','pose','target','true_twist','desired','command','tilt','contact_slip',
        'wheel_offset','request','opposed','latch','stop','moving','event','position_error','heading_error')}
    for step in range(round(45./DT)):
        physical_time = step*DT
        mu, _, active_events = world.update(index*DT, physical_time); base.set_friction(mu)
        pose, gyro = sensor_reading(base)
        observed = localization.update(pose, gyro, step); packet = proprio.sample(base)
        if observed is None or packet is None:
            base.step([0.,0.,0.]); continue
        if not aligned:
            origin = observed['pose']; c,s = np.cos(origin[2]),np.sin(origin[2])
            poses[:,:2] = poses[:,:2]@np.array([[c,s],[-s,c]])+origin[:2]
            poses[:,2] = wrap(poses[:,2]+origin[2]); aligned = True
        target, twist, phase = poses[index], twists[index], phases[index]
        desired = tracker.command(observed['pose'], target, twist, observed['twist'])
        command = pi.update(desired, observed['twist'])
        adapter.prepare(desired, observed['twist'], packet)
        # Evaluation is sampled before the corresponding command is applied.
        truth = base.measure(); actual_pose = np.array([truth['x_m'],truth['y_m'],truth['yaw_rad']])
        position_error = float(np.linalg.norm(actual_pose[:2]-target[:2]))
        heading_error = abs(float(wrap(actual_pose[2]-target[2])))
        base.step([command[0],0.,command[1]], target_adapter=adapter)
        values = dict(time=physical_time, reference_time=index*DT, pose=actual_pose, target=target.copy(),
            true_twist=[truth['vx_mps'],truth['vy_mps'],truth['yaw_rate_rps']], desired=desired,command=command,
            tilt=truth['tilt_rad'], contact_slip=truth['contact_slip_mps'], wheel_offset=adapter.wheel.copy(),
            request=adapter.signals['request'], opposed=adapter.signals['opposed'],latch=adapter.latch.copy(),
            stop=phase.startswith('stop'), moving=np.linalg.norm(twist)>0, event=bool(active_events),
            position_error=position_error, heading_error=heading_error)
        for key,value in values.items(): log[key].append(value)
        if truth['height_m'] < .22 or truth['tilt_rad'] > .7:
            upright = False; break
        at_stop_end = phase.startswith('stop') and (index==len(twists)-1 or phases[index+1]!=phase)
        if at_stop_end and not tracker.settled: continue
        if index == len(twists)-1:
            done = True; break
        index += 1
    arrays = {k:np.asarray(v) for k,v in log.items()}
    path = folder/f"{item['method']}_{item['label']}_{spec['name']}_s{seed}.npz"
    np.savez_compressed(path, **arrays)
    stop, moving = arrays['stop'], arrays['moving']
    row = dict(item, task=spec['name'], seed=seed, source=str(path), completed=done, upright=upright,
        elapsed_s=float(arrays['time'][-1]+DT), simulated_seconds=float(base.data.time), wall_seconds=time.perf_counter()-started,
        tracking_rmse_m=float(np.sqrt(np.mean(arrays['position_error'][moving]**2))),
        heading_rmse_rad=float(np.sqrt(np.mean(arrays['heading_error'][moving]**2))),
        stop_motion_m=float(np.linalg.norm(arrays['true_twist'][stop,:2],axis=1).sum()*DT),
        max_tilt_rad=float(arrays['tilt'].max()), final_position_error_m=float(arrays['position_error'][-1]),
        final_heading_error_rad=float(arrays['heading_error'][-1]), mean_contact_slip_mps=float(arrays['contact_slip'].mean()),
        opposition_fraction=float(np.any(arrays['opposed'],axis=1).mean()),
        offset_limit_fraction=float(np.any(np.abs(arrays['wheel_offset'])>=3.-1e-8,axis=1).mean()),
        slew_limited_fraction=float(np.any(np.abs(arrays['wheel_offset']-arrays['request'])>1e-8,axis=1).mean()),
        latch_changes=int(np.count_nonzero(np.diff(arrays['latch'].astype(int),axis=0))))
    print(item['method'],item['label'],spec['name'],seed,'done',done,'rmse',round(row['tracking_rmse_m'],3),flush=True)
    return row


def summarize(rows):
    result = []
    metrics = ('elapsed_s','tracking_rmse_m','heading_rmse_rad','stop_motion_m','final_position_error_m',
        'final_heading_error_rad','mean_contact_slip_mps','opposition_fraction','offset_limit_fraction','slew_limited_fraction','latch_changes')
    for method,label in dict.fromkeys((r['method'],r['label']) for r in rows):
        group = [r for r in rows if (r['method'],r['label'])==(method,label)]
        result.append(dict(method=method,label=label,episodes=len(group),completed=sum(r['completed'] for r in group),
            fallen=sum(not r['upright'] for r in group), max_tilt_rad=max(r['max_tilt_rad'] for r in group),
            **{key:float(np.mean([r[key] for r in group])) for key in metrics}))
    return result


def batch(folder, candidates, tasks, seeds, workers):
    folder.mkdir(parents=True,exist_ok=False)
    save_json(folder/'protocol.json',dict(candidates=candidates,tasks=tasks,seeds=seeds))
    jobs = [(folder,c,t,s) for c in candidates for t in tasks for s in seeds]
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for row in executor.map(run,jobs):
            rows.append(row); save_json(folder/'episodes.json',rows)
    save_json(folder/'summary.json',summarize(rows))
    return rows


def select(rows, candidates):
    lookup={(c['method'],c['label']):c for c in candidates}; selected=[configuration('none','base')]
    points=summarize(rows)
    for method in METHODS:
        group=[p for p in points if p['method']==method and not p['fallen']]
        completed=max(p['completed'] for p in group); group=[p for p in group if p['completed']==completed]
        keys=('tracking_rmse_m','stop_motion_m','max_tilt_rad')
        front=[group[i] for i in nondominated([[p[k] for k in keys] for p in group])]
        labels=dict.fromkeys(min(front,key=lambda p:p[k])['label'] for k in keys)
        selected.extend(lookup[method,label] for label in labels)
    return selected


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result=dict(protocol=json.loads((root/'protocol.json').read_text()),stages={}); all_rows=[]
    for stage in ('pilot','calibrate','validate'):
        rows=json.loads((root/stage/'episodes.json').read_text()); all_rows+=rows
        result['stages'][stage]=dict(points=summarize(rows), episodes=rows)
    result['cost']=dict(episodes=len(all_rows),simulated_seconds=sum(r['simulated_seconds'] for r in all_rows),
        episode_wall_seconds=sum(r['wall_seconds'] for r in all_rows),fallen=sum(not r['upright'] for r in all_rows),
        neural_training=0,external_pretraining_cost='unknown; existing policy reused')
    result['cases']=[dict(task=t,seed=s,points=summarize([r for r in rows if r['task']==t and r['seed']==s]))
        for t,s in dict.fromkeys((r['task'],r['seed']) for r in rows)]
    base={(r['task'],r['seed']):r for r in rows if r['method']=='none'}
    result['paired_improvements']=[dict(method=p['method'],label=p['label'],
        **{key:sum(r[key]<base[r['task'],r['seed']][key] for r in rows
            if (r['method'],r['label'])==(p['method'],p['label']))
            for key in ('tracking_rmse_m','stop_motion_m','max_tilt_rad')})
        for p in result['stages']['validate']['points'] if p['method']!='none']
    points=result['stages']['validate']['points']
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for method in ('none',)+METHODS:
        group=[p for p in points if p['method']==method]
        axes[0].scatter([p['stop_motion_m'] for p in group],[p['tracking_rmse_m'] for p in group],label=method)
        axes[1].scatter([p['stop_motion_m'] for p in group],[p['max_tilt_rad'] for p in group],label=method)
    axes[0].set(xlabel='Movement during stops (m)',ylabel='Moving-path RMSE (m)',title='Held-out task tradeoffs')
    axes[1].set(xlabel='Movement during stops (m)',ylabel='Maximum tilt (rad)',title='Posture retained separately')
    for ax in axes: ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(HERE/'screening_comparison.png',dpi=160);plt.close(fig)
    save_json(HERE/'screening_results.json',result);print(json.dumps(result['cost'],indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--stage',choices=('pilot','calibrate','validate','report'),required=True)
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args();root=args.root
    if args.stage=='pilot':
        root.mkdir(parents=True,exist_ok=False);p=protocol();save_json(root/'protocol.json',p)
        batch(root/'pilot',[configuration('none','base')],p['development'],p['development_seeds'],args.workers)
    else:
        p=json.loads((root/'protocol.json').read_text())
        if args.stage=='calibrate':
            candidates=designs();rows=batch(root/'calibrate',candidates,p['development'],p['development_seeds'],args.workers)
            save_json(root/'selected.json',select(rows,candidates))
        elif args.stage=='validate':
            batch(root/'validate',json.loads((root/'selected.json').read_text()),p['validation'],p['validation_seeds'],args.workers)
        else:report(root)


if __name__=='__main__':main()
