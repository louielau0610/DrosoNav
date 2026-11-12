"""Physical heading-memory/cue-conflict study with hidden wheel capability changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from channel_competition.experiment import route
from common.experiment import save_json
from common.go2w.base import Go2WBase
from common.go2w.geometry import RADIUS, HALF_TRACK, SIDE
from common.go2w.navigation import DT, Localization, SensorConfig, TerminalPathTracker, LocalModule, sensor_reading, wrap
from common.go2w.sensory_interface import HeadingCues, Proprioception
from transient_persistent.heading import HeadingParameters, HeadingState

HERE=Path(__file__).parent


def event(kind, onset=4.4, duration=1.2, source=0, value=.65):
    return dict(kind=kind,onset=onset,duration=duration,source=source,value=value)


def protocol():
    development=[dict(name='clean',events=[]),
        dict(name='transient',events=[event('cue')]),
        dict(name='persistent',events=[event('cue',duration=7.,source=1,value=-.65)]),
        dict(name='blind_drive',events=[event('blind',onset=5.2,duration=1.6),event('drive',duration=8.,value=.55)])]
    validation=[dict(name='mirror_clean',mirror=-1.,speed_scale=.9,events=[]),
        dict(name='mirror_transient',mirror=-1.,speed_scale=.9,events=[event('cue',onset=5.,duration=1.8,source=1,value=-.5)]),
        dict(name='mirror_persistent',mirror=-1.,speed_scale=.9,events=[event('cue',onset=5.,duration=9.,source=0,value=.5)]),
        dict(name='fast_blind',speed_scale=1.1,events=[event('blind',onset=5.5,duration=2.)]),
        dict(name='fast_drive',speed_scale=1.1,events=[event('drive',onset=5.,duration=10.,value=.6)]),
        dict(name='fast_conflict_drive',speed_scale=1.1,events=[event('drive',onset=5.,duration=10.,value=.6),event('cue',onset=5.5,duration=8.,source=0,value=-.5)]),
        dict(name='source_swap',events=[event('cue',onset=4.5,duration=3.,source=0,value=.6),event('cue',onset=8.,duration=3.,source=1,value=-.6)]),
        dict(name='correlated_drift',events=[event('drift',onset=4.5,duration=10.,value=.03)])]
    return dict(development=development,validation=validation,development_seeds=[1201],validation_seeds=[1211,1212],
        task='Reuse continuous turn/brake/stop/restart path and PI; 45 s deadline. Estimator supplies heading and gyro-bias-corrected yaw rate upstream of shared tracker. No extra wheel feedback.',
        hypothesis='Persistent heading state and source-specific consistency can separate a misleading landmark from actual movement or loss of motor authority. Not a neural-exclusivity hypothesis.',
        information='Two abstract landmark heading sources at 25 Hz/40 ms; gyro at 50 Hz with independent noise. Source variances, offsets, world events and motor gain are hidden. Position localization stays available and unchanged; this is not full visual navigation.',
        methods='Cue-only circular mean/hold; fixed complementary filter; heading-plus-gyro-bias Kalman; source-adaptive Kalman; 32-unit recurrent ring with the same source-consistency learning rule as adaptive Kalman.',
        biological_basis='https://doi.org/10.1038/s41593-024-01823-z ; recurrent heading and plastic sensory influence motivate the ring. Cosine recurrence, normalization, learning rule and robot readout are engineering choices, not a reconstruction or reproduction of that paper.',
        calibration='Four configurations per comparator on identical four development tasks. Select completion count, then heading RMSE. Parameters fixed before new task/seed validation.',
        interventions='Ring fixed source weights; ring population/heading reset to initial heading each step, retaining the reliability states. Both inherit selected parameters, without retuning.',
        limitations='Ideal IMU/joint signals remain inside pretrained low-level policy. Drive gain scales wheel motor force in physics. No learned body-capability model yet. Correlated drift is a stress boundary, not a proof of general unobservability.',
        metrics='True heading-state error, actual path/goal errors, estimated versus physical goal completion, stop travel, tilt, contact slip, source weights and population concentration. No event labels in controllers.',
        pretraining='Existing rl_sar policy, original training cost unknown; no new neural gradient training. Online reliability/bias state updates are counted as adaptation.')


def config(method,label='base',**kwargs):
    return dict(method=method,label=label,parameters=asdict(HeadingParameters(**kwargs)))


def designs():
    result=[]
    for i,tau in enumerate((.1,.3,1.,3.)): result.append(config('complementary',f'c{i}',correction_tau=tau))
    for i,q in enumerate((.001,.005,.02,.08)): result.append(config('kalman',f'k{i}',process_variance=q))
    for i,q in enumerate((.005,.02)):
        for j,tau in enumerate((.3,1.5)): result.append(config('adaptive',f'a{i}{j}',process_variance=q,reliability_tau=tau))
    for i,strength in enumerate((.4,1.2)):
        for j,tau in enumerate((.3,1.5)): result.append(config('ring',f'r{i}{j}',cue_strength=strength,reliability_tau=tau))
    return result


def ordinary_refinement():
    # Measured gyro noise .008 rad/s at DT implies about 1.28e-6 rad^2/s
    # heading diffusion, below the initial exploratory Kalman range.
    result=[config('gyro')]
    for i,q in enumerate((1e-6,1e-5,1e-4)): result.append(config('kalman',f'low{i}',process_variance=q))
    for i,q in enumerate((1e-6,1e-4)):
        for j,tau in enumerate((.3,1.5)): result.append(config('adaptive',f'low{i}{j}',process_variance=q,reliability_tau=tau))
    return result


def world_inputs(spec,t):
    offsets=np.zeros(2); visible=np.ones(2,dtype=bool); efficiency=1.; gyro_bias=0.; active=[]
    for e in spec['events']:
        if not e['onset']<=t<e['onset']+e['duration']: continue
        active.append(e['kind'])
        if e['kind']=='cue': offsets[e['source']]+=e['value']
        elif e['kind']=='blind': visible[:]=False
        elif e['kind']=='drive': efficiency=min(efficiency,e['value'])
        elif e['kind']=='gyro': gyro_bias+=e['value']
        elif e['kind']=='drift':
            offsets[:]+=e['value']*(t-e['onset']); gyro_bias+=e['value']
    return offsets,visible,efficiency,gyro_bias,active


def run(job):
    folder,item,spec,seed=job; started=time.perf_counter()
    base=Go2WBase(); base.set_friction(.8); base.prepare(seed)
    nominal_gain=base.model.actuator_gainprm[base.aids[12:],0].copy()
    poses,twists,phases=route(spec)
    localization=Localization(SensorConfig(),seed); proprio=Proprioception(seed); cues=HeadingCues(seed)
    rng=np.random.default_rng(seed+390031)
    estimator=HeadingState(item['method'],HeadingParameters(**item['parameters']))
    tracker,pi=TerminalPathTracker(),LocalModule('pi')
    index=0; aligned=False; reported=False; upright=True
    keys=('time','reference_time','pose','target','estimated_heading','heading_error','position_error','goal_heading_error',
        'desired','command','true_twist','stop','moving','tilt','contact_slip','weights','variance','bias','concentration',
        'innovation','activity','cue_yaw','cue_valid','cue_step','gyro','mismatch','motor_tracking','efficiency','event')
    log={key:[] for key in keys}
    for step in range(round(45./DT)):
        t=step*DT
        offsets,visible,efficiency,gyro_bias,active=world_inputs(spec,t)
        base.model.actuator_gainprm[base.aids[12:],0]=nominal_gain*efficiency
        sensor_pose,sensor_gyro=sensor_reading(base)
        localized=localization.update(sensor_pose,sensor_gyro,step)
        packet=proprio.sample(base)
        packets=cues.sample(sensor_pose[2],step,offsets=offsets,visible=visible)
        gyro=sensor_gyro+gyro_bias+rng.normal(0.,.008)
        estimate=estimator.update(gyro,packets,step)
        if localized is None or packet is None or estimate is None:
            base.step([0.,0.,0.]); continue
        if not aligned:
            # Shared sensor-defined initial frame; no ground-truth origin.
            yaw=estimator.initial_heading; c,s=np.cos(yaw),np.sin(yaw)
            poses[:,:2]=poses[:,:2]@np.array([[c,s],[-s,c]])+localized['pose'][:2]
            poses[:,2]=wrap(poses[:,2]+yaw); aligned=True
        observed_pose=np.r_[localized['pose'][:2],estimate['heading']]
        forward=np.array([np.cos(estimate['heading']),np.sin(estimate['heading'])])
        measured=np.array([localization.velocity_world@forward,estimate['yaw_rate']])
        target,twist,phase=poses[index],twists[index],phases[index]
        desired=tracker.command(observed_pose,target,twist,measured)
        command=pi.update(desired,measured)
        truth=base.measure(); actual=np.array([truth['x_m'],truth['y_m'],truth['yaw_rad']])
        last_packet=packets[-1] if packets else dict(yaw=np.zeros(2),valid=np.zeros(2,dtype=bool),step=-1)
        values=dict(time=t,reference_time=index*DT,pose=actual,target=target.copy(),estimated_heading=estimate['heading'],
            heading_error=abs(float(wrap(estimate['heading']-actual[2]))),position_error=float(np.linalg.norm(actual[:2]-target[:2])),
            goal_heading_error=abs(float(wrap(actual[2]-target[2]))),desired=desired,command=command,
            true_twist=[truth['vx_mps'],truth['vy_mps'],truth['yaw_rate_rps']],stop=phase.startswith('stop'),
            moving=np.linalg.norm(twist)>0,tilt=truth['tilt_rad'],contact_slip=truth['contact_slip_mps'],
            **{k:estimate[k] for k in ('weights','variance','bias','concentration','innovation','activity')},
            cue_yaw=last_packet['yaw'],cue_valid=last_packet['valid'],cue_step=last_packet['step'],gyro=gyro,
            mismatch=packet['dq'][12:]-(measured[0]+SIDE*HALF_TRACK*measured[1])/RADIUS,
            motor_tracking=packet['wheel_target']-packet['dq'][12:],efficiency=efficiency,event=bool(active))
        for key,value in values.items(): log[key].append(value)
        base.step([command[0],0.,command[1]])
        if truth['height_m']<.22 or truth['tilt_rad']>.7: upright=False; break
        at_stop_end=phase.startswith('stop') and (index==len(twists)-1 or phases[index+1]!=phase)
        if at_stop_end and not tracker.settled: continue
        if index==len(twists)-1: reported=True; break
        index+=1
    a={k:np.asarray(v) for k,v in log.items()}
    path=folder/f"{item['method']}_{item['label']}_{spec['name']}_s{seed}.npz"; np.savez_compressed(path,**a)
    completed=reported and a['position_error'][-1]<.05 and a['goal_heading_error'][-1]<.10
    row=dict(item,task=spec['name'],seed=seed,source=str(path),reported_complete=reported,completed=bool(completed),upright=upright,
        heading_rmse_rad=float(np.sqrt(np.mean(a['heading_error']**2))),max_heading_error_rad=float(a['heading_error'].max()),
        tracking_rmse_m=float(np.sqrt(np.mean(a['position_error'][a['moving']]**2))),
        stop_motion_m=float(np.linalg.norm(a['true_twist'][a['stop'],:2],axis=1).sum()*DT),
        max_tilt_rad=float(a['tilt'].max()),final_position_error_m=float(a['position_error'][-1]),
        final_heading_error_rad=float(a['goal_heading_error'][-1]),elapsed_s=float(a['time'][-1]+DT),
        simulated_seconds=float(base.data.time),wall_seconds=time.perf_counter()-started)
    print(item['method'],item['label'],spec['name'],seed,'done',completed,'heading',round(row['heading_rmse_rad'],3),flush=True)
    return row


def summarize(rows):
    result=[]
    for method,label in dict.fromkeys((r['method'],r['label']) for r in rows):
        group=[r for r in rows if (r['method'],r['label'])==(method,label)]
        result.append(dict(method=method,label=label,episodes=len(group),completed=sum(r['completed'] for r in group),
            reported_complete=sum(r['reported_complete'] for r in group),fallen=sum(not r['upright'] for r in group),
            **{key:float(np.mean([r[key] for r in group])) for key in ('heading_rmse_rad','tracking_rmse_m','stop_motion_m','elapsed_s','final_position_error_m','final_heading_error_rad')},
            max_tilt_rad=max(r['max_tilt_rad'] for r in group),max_heading_error_rad=max(r['max_heading_error_rad'] for r in group)))
    return result


def batch(folder,candidates,tasks,seeds,workers):
    folder.mkdir(parents=True,exist_ok=False)
    save_json(folder/'protocol.json',dict(candidates=candidates,tasks=tasks,seeds=seeds))
    jobs=[(folder,c,t,s) for c in candidates for t in tasks for s in seeds]; rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(run,jobs): rows.append(row); save_json(folder/'episodes.json',rows)
    save_json(folder/'summary.json',summarize(rows)); return rows


def select(rows,candidates):
    points=summarize(rows); chosen=[config('cue')]
    if any(c['method']=='gyro' for c in candidates): chosen.append(config('gyro'))
    for method in ('complementary','kalman','adaptive','ring'):
        group=[p for p in points if p['method']==method]
        best=min(group,key=lambda p:(-p['completed'],p['fallen'],p['heading_rmse_rad']))
        chosen.append(next(c for c in candidates if (c['method'],c['label'])==(method,best['label'])))
    return chosen


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result=dict(protocol=json.loads((root/'protocol.json').read_text()),stages={}); all_rows=[]
    for stage in ('pilot','calibrate','refine_existing','refine_new','validate','ablate','matched'):
        rows=json.loads((root/stage/'episodes.json').read_text()); all_rows+=rows
        result['stages'][stage]=dict(points=summarize(rows),episodes=rows)
    result['cost']=dict(episodes=len(all_rows),simulated_seconds=sum(r['simulated_seconds'] for r in all_rows),
        episode_wall_seconds=sum(r['wall_seconds'] for r in all_rows),fallen=sum(not r['upright'] for r in all_rows),
        neural_gradient_updates=0,external_pretraining_cost='unknown; shared pretrained policy')
    result['followup']='After seeing validation, match adaptive Kalman reliability time to the selected ring, keeping its other parameters. Same 18 cases are reused; this is a diagnostic, not independent confirmation or reoptimization.'
    rows=result['stages']['validate']['episodes']+result['stages']['ablate']['episodes']+result['stages']['matched']['episodes']
    result['cases']=[dict(task=t,seed=s,points=summarize([r for r in rows if (r['task'],r['seed'])==(t,s)]))
        for t,s in dict.fromkeys((r['task'],r['seed']) for r in rows)]
    result['source_diagnostics']=[]
    specs={s['name']:s for s in result['protocol']['validation']}
    for row in rows:
        if row['method'] not in ('adaptive','ring','ring_fixed'): continue
        with np.load(row['source']) as data:
            for e in specs[row['task']]['events']:
                if e['kind']!='cue': continue
                mask=(data['time']>=e['onset']+.04)&(data['time']<e['onset']+e['duration'])
                k=e['source']; weights=data['weights'][mask]
                result['source_diagnostics'].append(dict(method=row['method'],label=row['label'],task=row['task'],seed=row['seed'],source=k,
                    changed_source_weight=float(weights[:,k].mean()),unchanged_source_weight=float(weights[:,1-k].mean()),
                    lower_weight_fraction=float((weights[:,k]<weights[:,1-k]).mean())))
    points=summarize(rows); fig,axes=plt.subplots(1,3,figsize=(14,4))
    names=[('adaptive\nmatched' if p['label']=='matched' else p['method'].replace('_','\n')) for p in points]; x=np.arange(len(points))
    for ax,key,title in zip(axes,('heading_rmse_rad','tracking_rmse_m','completed'),('Heading RMSE (rad)','Moving path RMSE (m)','Physical goal completion')):
        values=[p[key]/p['episodes'] if key=='completed' else p[key] for p in points]
        if key=='completed': ax.bar(x,values)
        else: ax.scatter(x,values); ax.set_yscale('log'); title+='; log scale'
        ax.set_xticks(x,names,rotation=45,ha='right',fontsize=8); ax.set_title(title); ax.grid(axis='y',alpha=.2)
    axes[2].set_ylim(0,1.05); fig.tight_layout();fig.savefig(HERE/'state_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,6),sharex='col')
    for col,task in enumerate(('source_swap','fast_gyro_bias')):
        for method in ('gyro','complementary','adaptive','ring','adaptive_matched'):
            row=next(r for r in rows if (r['method']+('_matched' if r['label']=='matched' else ''))==method and r['task']==task and r['seed']==result['protocol']['validation_seeds'][0])
            with np.load(row['source']) as data:
                mask=data['time']<18.
                axes[0,col].plot(data['time'][mask],data['heading_error'][mask],label=method,linewidth=1)
                if method=='ring':
                    for k in range(2): axes[1,col].plot(data['time'][mask],data['weights'][mask,k],label=f'cue {k}',linewidth=1)
        axes[0,col].set(title=task,ylabel='Absolute heading error (rad)')
        axes[1,col].set(xlabel='Physical time (s)',ylabel='Ring source weight',ylim=(0,1.05))
        for ax in axes[:,col]: ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(HERE/'state_memory.png',dpi=160);plt.close(fig)
    save_json(HERE/'state_results.json',result);print(json.dumps(result['cost'],indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--stage',choices=('pilot','calibrate','refine','validate','ablate','matched','report'),required=True);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();root=args.root
    if args.stage=='pilot':
        root.mkdir(parents=True,exist_ok=False);p=protocol();save_json(root/'protocol.json',p)
        batch(root/'pilot',[config(m) for m in ('cue','adaptive','ring')],p['development'],p['development_seeds'],args.workers)
    else:
        p=json.loads((root/'protocol.json').read_text())
        if args.stage=='calibrate':
            candidates=designs(); rows=batch(root/'calibrate',candidates,p['development'],p['development_seeds'],args.workers)
            save_json(root/'selected.json',select(rows,candidates))
        elif args.stage=='refine':
            extra=dict(name='gyro_bias',events=[event('gyro',onset=4.4,duration=8.,value=.025)])
            p['development'].append(extra)
            p['validation'].append(dict(name='fast_gyro_bias',speed_scale=1.1,events=[event('gyro',onset=5.,duration=10.,value=-.03)]))
            p['ordinary_refinement']='Before validation, add a gyro-only baseline, 3 nominal-noise Kalman configurations and 4 adaptive configurations. Add gyro bias development condition to all 16 existing configurations; all 8 new configurations see all five development conditions. Thus complementary/ring have 4 configurations, Kalman 7, adaptive 8. This follows pilot evidence, not an independent pre-registered study.'
            save_json(root/'protocol.json',p)
            old=designs(); new=ordinary_refinement()
            rows=json.loads((root/'calibrate'/'episodes.json').read_text())
            rows+=batch(root/'refine_existing',old,[extra],p['development_seeds'],args.workers)
            rows+=batch(root/'refine_new',new,p['development'],p['development_seeds'],args.workers)
            save_json(root/'selected.json',select(rows,old+new))
        elif args.stage=='validate':
            batch(root/'validate',json.loads((root/'selected.json').read_text()),p['validation'],p['validation_seeds'],args.workers)
        elif args.stage=='ablate':
            ring=next(c for c in json.loads((root/'selected.json').read_text()) if c['method']=='ring')
            candidates=[dict(ring,method=m) for m in ('ring_fixed','ring_no_memory')]
            batch(root/'ablate',candidates,p['validation'],p['validation_seeds'],args.workers)
        elif args.stage=='matched':
            selected=json.loads((root/'selected.json').read_text())
            ring=next(c for c in selected if c['method']=='ring'); adaptive=next(c for c in selected if c['method']=='adaptive')
            matched=dict(adaptive,label='matched',parameters=dict(adaptive['parameters'],reliability_tau=ring['parameters']['reliability_tau']))
            batch(root/'matched',[matched],p['validation'],p['validation_seeds'],args.workers)
        else: report(root)


if __name__=='__main__': main()
