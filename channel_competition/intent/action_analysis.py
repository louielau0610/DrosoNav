"""Offline attribution and paired summaries; never used by online selection."""
import json
import argparse
import re
from pathlib import Path
import numpy as np
from .action_study import ROOT,OLD,read_trace
from .experiment import write_json


def rejection_details():
    from types import SimpleNamespace
    from common.go2w.dynamic_navigation import DynamicCourse
    from common.go2w.dynamic_continuation import ContinuationNavigator
    from common.go2w.dynamic_sensing import ObstacleTracks
    records=[]
    rows=json.loads((ROOT/'detail/episodes.json').read_text())
    if (ROOT/'detail_earliest/episodes.json').exists():rows+=json.loads((ROOT/'detail_earliest/episodes.json').read_text())
    for row in rows:
        course=DynamicCourse(row['spec'])
        nav=ContinuationNavigator(SimpleNamespace(goal=course.goal,limits=course.limits,obstacles=course.obstacles))
        tracks=ObstacleTracks()
        for frame in read_trace(row['diagnostic_trace']):
            if 'tracked_state' not in frame:continue
            step=frame['step'];tracks.tracks=frame['tracked_state'];nav.motion_axes=frame['motion_axes']
            variance=frame['variance'];reasons=[];n=len(frame['cost'])
            for forecast in frame['forecasts']:
                for path_name,paths in [('nominal_path',frame['paths'][1:11]),('backup',frame['backup']['paths'])]:
                    for uncertainty in (False,True):
                        first=np.ones(paths.shape[1],bool)
                        for k,poses in enumerate(paths):
                            clearance=nav.margins(poses,[forecast],k,variance,uncertainty=uncertainty,include_map=False)
                            bad=(clearance<.12)&first
                            if uncertainty:
                                nominal=nav.margins(poses,[forecast],k,variance,uncertainty=False,include_map=False)
                                bad &= nominal>=.12
                            for index in np.flatnonzero(bad):
                                reasons.append(dict(candidate=int(index//3 if path_name=='backup' else index),
                                    backup_variant=int(index%3) if path_name=='backup' else None,
                                    condition=path_name+('_boundary_only' if uncertainty else '_mean'),
                                    object=forecast['identity'],prediction_time_s=float((k+1)*.12),
                                    clearance_m=float(clearance[index]),mean=forecast['centers'][k].tolist(),
                                    radius_m=float(forecast['radius'][k] if uncertainty else forecast['physical_radius'])))
                            first &= clearance>=.12
            for index in np.flatnonzero(~frame['backup']['stopped']):
                reasons.append(dict(candidate=int(index//3),backup_variant=int(index%3),
                    condition='backup_not_stopped',object=None,prediction_time_s=1.2))
            ends=frame['backup']['paths'][-1]
            for identity,memory in nav.motion_axes.items():
                track=tracks.tracks[identity]
                if memory['axis'] is None or track['step']-memory['last_motion']>150 or (step-track['step'])*.02>tracks.maximum_age_s:continue
                clear=nav.legacy_stopping_place(ends,[(track,memory['axis'])],step)
                for index in np.flatnonzero(~clear):
                    reasons.append(dict(candidate=int(index//3),backup_variant=int(index%3),
                        condition='legacy_parking_window',object=identity,prediction_time_s=1.2,
                        checked_absolute_interval_s=[step*.02,step*.02+1.2],
                        endpoint_arrival_s=step*.02+1.2))
            proof=nav.stopping_place(ends,tracks,step,arrival_s=1.2,hold_s=1.2,variance=variance)
            hold_times=np.linspace(1.2,2.4,11)
            for forecast in nav.forecasts(tracks,step,hold_times):
                for uncertainty in (False,True):
                    first=np.ones(len(ends),bool)
                    for k,t in enumerate(hold_times):
                        clear=nav.margins(ends,[forecast],k,variance,uncertainty=uncertainty,include_map=False)
                        bad=(clear<.12)&first
                        if uncertainty:bad &= nav.margins(ends,[forecast],k,variance,uncertainty=False,include_map=False)>=.12
                        for index in np.flatnonzero(bad):
                            reasons.append(dict(candidate=int(index//3),backup_variant=int(index%3),
                                condition='arrival_hold_'+('boundary_only' if uncertainty else 'mean'),
                                object=forecast['identity'],prediction_time_s=float(t),
                                absolute_time_s=step*.02+t,clearance_m=float(clear[index])))
                        first &= clear>=.12
            records.append(dict(method=row['method'],time_s=frame['time_s'],selected=frame['selected'],
                feasible=int(frame['feasible'].sum()),rejections=reasons,
                future_hold_safe=proof['safe'].tolist(),
                future_hold_first_conflict_s=[float(t) if np.isfinite(t) else None for t in proof['first_conflict_time_s']],
                future_hold_interval_s=[proof['arrival_time_s'],proof['valid_until_s']]))
    write_json(ROOT/'detail/rejections.json',records)


def summarize():
    stages={};all_rows=[]
    for name in ('diagnosis','branches','recovery_branches','public_fix','recovery_fix','origin_fix',
                 'execution_fix','action_branches','public_branches','detail','detail_earliest','validation'):
        path=ROOT/name/'episodes.json'
        if not path.exists():continue
        rows=json.loads(path.read_text());all_rows.extend(rows)
        stages[name]=[dict(method=r['method'],seed=r['seed'],elapsed_s=r['elapsed_s'],
            safe_completed=r['safe_completed'],contact=r['collision'],
            contact_seconds=r['collision_contact_seconds'],safety_violation=r['safety_violation'],
            physically_arrived=r['physically_arrived'],reported_complete=r['reported_complete'],
            retreat_s=r['mode_seconds']['retreat'],wait_s=r['wait_seconds'],passages=r['true_object_passages'],
            changed_candidates=r.get('intent',{}).get('changed_candidates',0),source=r['source']) for r in rows]
    equivalence=json.loads((ROOT/'equivalence/equivalence.json').read_text());all_rows.extend(r['row'] for r in equivalence)
    cost=[]
    for row in all_rows:
        start=0.
        if row.get('resumed_from'):start=int(re.search(r'_step(\d+)',row['resumed_from']).group(1))*.02
        cost.append(dict(source=row['source'],new_task_s=row.get('executed_task_seconds',row['elapsed_s']-start),
                         initialization_s=row.get('initialization_seconds',3.5),worker_wall_s=row['wall_seconds']))
    video_sources={}
    for name in ('split_safe_complete','split_safe_complete_validation','single_contact_failure','single_contact_failure_validation'):
        path=OLD/'validation'/f'{name}.json'
        if path.exists():video_sources[name]=json.loads(path.read_text())
    training={}
    for name in ('action_training','public_training'):
        path=ROOT/name/'results.json'
        if not path.exists():continue
        data=json.loads(path.read_text())
        training[name]=dict(outcomes=data['outcomes'],completion_time_identified=data['completion_time_identified'],
            gradient_updates=data['gradient_updates'],wall_seconds=data['wall_seconds'],
            models={k:dict(selected_epoch=v['selected_epoch'],development_loss=v['development_loss'],
                development_brier=v['development_brier'],budget=v['budget']) for k,v in data['models'].items()})
        samples=json.loads((ROOT/name/'samples.json').read_text())
        training[name]['split_outcomes']={split:{status:sum(s['split']==split and s['outcome']['status']==status for s in samples)
            for status in sorted({s['outcome']['status'] for s in samples})} for split in ('train','development')}
    paired=[]
    validation=ROOT/'validation/episodes.json'
    if validation.exists():
        rows=json.loads(validation.read_text())
        for seed in sorted({r['seed'] for r in rows}):
            baseline=next(r for r in rows if r['seed']==seed and r['method']=='cost_only')
            original=np.load(baseline['source'])
            for row in rows:
                if row['seed']!=seed or row['method']=='cost_only':continue
                a=np.load(row['source'])
                paired.append(dict(seed=seed,method=row['method'],
                    identical_physics=original['pose'].shape==a['pose'].shape and np.array_equal(original['pose'],a['pose']),
                    identical_commands=original['command'].shape==a['command'].shape and np.array_equal(original['command'],a['command']),
                    changed_candidates=row['intent']['changed_candidates']))
    action_changes=[]
    if validation.exists():
        for row in json.loads(validation.read_text()):
            trace=json.loads(Path(row['intent']['trace']).read_text())
            for record in trace:
                if not record['changed_candidate']:continue
                a,b=record['selected'],record['default']
                prediction=record.get('action_prediction')
                action_changes.append(dict(seed=row['seed'],method=row['method'],time_s=record['time_s'],
                    selected=a,default=b,cost_delta=record['candidate_cost'][a]-record['candidate_cost'][b],
                    selected_wait_s=record['candidate_wait_s'][a],default_wait_s=record['candidate_wait_s'][b],
                    selected_speed=record['candidate_speed'][a],default_speed=record['candidate_speed'][b],
                    selected_identity=record['identities'][a],default_identity=record['identities'][b],
                    protected_handoff=record['retained_route_handoff'],
                    selected_probability=prediction['completion_probability'][a] if prediction else None,
                    default_probability=prediction['completion_probability'][b] if prediction else None,
                    selected_time=prediction['completion_seconds'][a] if prediction else None,
                    default_time=prediction['completion_seconds'][b] if prediction else None))
    availability_losses={}
    for name in ('cost_only','decision_single'):
        a=np.load(ROOT/'diagnosis'/f'{name}_phase_shift_s29121.npz')
        lost=(a['feasible_candidates']==0)&np.r_[True,a['feasible_candidates'][:-1]>0]
        availability_losses[name]=a['time'][lost].tolist()
    report=dict(stages=stages,action_changes=action_changes,availability_losses=availability_losses,
        equivalence=[dict(method=r['method'],exact=r['exact'],differences=r['maximum_absolute_differences']) for r in equivalence],
        paired_validation=paired,training=training,old_video_metadata=video_sources,
        accounting=dict(physical_runs=len(cost),new_task_simulated_s=sum(r['new_task_s'] for r in cost),
            initialization_s=sum(r['initialization_s'] for r in cost),worker_wall_seconds=sum(r['worker_wall_s'] for r in cost),
            low_level_training_updates=0,currency_cost=None,external_training_cost=None,runs=cost))
    write_json(ROOT/'analysis.json',report)
    validation_rows=stages.get('validation',[])
    print(dict(physical_runs=len(cost),new_task_simulated_s=report['accounting']['new_task_simulated_s'],
        validation={name:dict(cases=sum(r['method']==name for r in validation_rows),
            safe=sum(r['method']==name and r['safe_completed'] for r in validation_rows))
            for name in sorted({r['method'] for r in validation_rows})},
        identical_to_public=sum(r['identical_physics'] for r in paired)))


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=json.loads((ROOT/'validation/episodes.json').read_text())
    methods=['cost_only','action_evidence','action_feedforward','action_single','action_split']
    seeds=sorted({r['seed'] for r in rows});fig,axes=plt.subplots(1,len(seeds),figsize=(13,4.4),sharey=True)
    for ax,seed in zip(axes,seeds):
        group=[next(r for r in rows if r['seed']==seed and r['method']==m) for m in methods]
        x=np.arange(len(group));bottom=np.zeros(len(group))
        for category,color in [('advance','#3386b8'),('detour','#6bb69b'),('wait','#e8bf62'),('retreat','#d77860'),('dock','#9f89b8')]:
            values=np.array([r['mode_seconds'].get(category,0.) if category!='detour' else
                r['mode_seconds']['left_detour']+r['mode_seconds']['right_detour'] for r in group])
            ax.bar(x,values,bottom=bottom,label=category,color=color);bottom+=values
        for i,row in enumerate(group):
            ax.text(i,bottom[i]+1.3,'safe' if row['safe_completed'] else 'contact' if row['collision'] else 'failed',ha='center',fontsize=8)
        ax.set_title(f'{group[0]["task"]}\nseed {seed}');ax.set_xticks(x,['public','evidence','no recur.','single','split'],rotation=25)
        ax.set_ylim(0,68);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Task time (s)')
    handles,labels=axes[-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=5,fontsize=9)
    fig.suptitle('Frozen validation: safety, waiting and retreat',fontsize=12)
    fig.tight_layout(rect=(0,.08,1,.96));fig.savefig(ROOT/'validation_comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT)
    ROOT=parser.parse_args().root
    rejection_details();summarize()
    if (ROOT/'validation/completion.json').exists():plot()
