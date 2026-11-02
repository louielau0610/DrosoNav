"""Actual dynamic closed-loop endpoints, clustered intervals and motion counterfactuals."""
import argparse
from collections import defaultdict, Counter
from functools import lru_cache
import csv
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from research.flynav_v03.features import ROOT
from research.flynav_v03.dynamic_run import read
from research.flynav_v03.dynamic_world import DynamicWorld, CATEGORIES
from research.flynav_v03.formal import save_rows
from research.flynav_v03.experiment import save_json


def rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


@lru_cache(maxsize=2)
def aliases(out):
    return {(r['strategy'],int(r['seed'])):r['trace_strategy'] for r in read(out/'evaluation_aliases.json')}


def trace_path(out,strategy,seed,mode,condition,scene,variant='single'):
    actual=aliases(out).get((strategy,int(seed)),strategy)
    return out/'final/trajectories'/f'{actual}_{seed}_{mode}_{condition}_{scene}_{variant}.json'


def num(row,key):
    value=row.get(key)
    return float(value) if value not in [None,'','None'] else np.nan


def avg(data,key):
    a=np.array([num(r,key) for r in data]);return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def world_values(data,strategy,key):
    d=defaultdict(list)
    for r in data:
        if r['strategy']==strategy:d[r['scene']].append(num(r,key))
    return {k:float(np.nanmean(v)) for k,v in d.items() if np.isfinite(v).any()}


def paired(data,left,right,key):
    a=world_values(data,left,key);b=world_values(data,right,key);worlds=sorted(set(a)&set(b))
    assert worlds, (left,right,key)
    delta=np.array([a[w]-b[w] for w in worlds]);rng=np.random.default_rng(903029)
    boot=delta[rng.integers(len(delta),size=(1000,len(delta)))].mean(1);lo,hi=np.quantile(boot,[.025,.975])
    return dict(left=left,right=right,metric=key,worlds=len(worlds),difference=float(delta.mean()),ci_low=float(lo),ci_high=float(hi))


def pretty(name):
    return name.replace('BioTrainable','Bio').replace('UnstructuredSmall','Small').replace('BioScrambled','Scrambled').replace('_',' ')


def pct(x):return f'{100*x:.1f}%'


def ci_text(row):return f'{row["difference"]*100:+.1f}个百分点 [{row["ci_low"]*100:+.1f}, {row["ci_high"]*100:+.1f}]'


def table(headers,data):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in data)+'\n'


def aggregate(data,keys):
    grouped=defaultdict(list)
    for r in data:grouped[tuple(r[k] for k in keys)].append(r)
    answer=[]
    for values,part in sorted(grouped.items()):
        item=dict(zip(keys,values));item.update(episodes=len(part),worlds=len({r['scene'] for r in part}))
        for k in ['success','collision','timeout','duration_s','arrival_time_s','stationary_s','necessary_wait_proxy_s','unnecessary_wait_proxy_s','mean_speed','path_m','minimum_swept_gap',
            'goal_region_path_efficiency_lower_bound','recovered_direction','preemptive_turn_proxy','flow_coverage','response_latency_s']:item[k]=avg(part,k)
        answer.append(item)
    return answer


def training(out,cfg):
    val=[];fits=[];budgets=[];distributions=[];coverage=[];step_counts=[];late=[];late_summary=[];loss_series=defaultdict(list)
    for arm in cfg['arms']:
        for seed in cfg['training_seeds']:
            val+=rows(out/f'validation_{arm}_{seed}.csv');fits+=rows(out/f'train_curves_{arm}_{seed}.csv');budgets+=rows(out/f'budgets_{arm}_{seed}.csv')
            log=rows(out/f'train_steps_{arm}_{seed}.csv')
            for base in cfg['models']:
                part=[r for r in log if r['strategy']==base+'_'+arm]
                assert len(part)==2048
                step_counts.append(dict(strategy=base+'_'+arm,seed=seed,updates=len(part)))
                loss_series[(base,arm)].append(np.array([float(r['loss']) for r in part]))
            pool=[]
            for p in sorted((out/'data').glob(f'queries_{arm}_{seed}_r*.csv')):pool+=rows(p)
            assert len(pool)==11520
            count_before=len(late)
            for p in sorted((out/'trajectories').glob(f'collect_{arm}_{seed}_r*.json')):
                obj=read(p)
                for frame in obj['trajectory']:
                    if frame['expert_action'] is not None and frame['collision']:
                        late.append(dict(obj['identity'],episode=frame['episode'],frame=frame['before']['steps'],time_s=frame['before']['time'],
                            expert_action=frame['expert_action'],queued_action=frame['queued_action'],pending=frame['before']['pending'],
                            immediate_pending_step_contact=True))
            late_summary.append(dict(arm=arm,seed=seed,labels=len(pool),immediate_pending_step_contact_labels=len(late)-count_before))
            for c in CATEGORIES:
                sub=[r for r in pool if r['category']==c]
                coverage.append(dict(arm=arm,seed=seed,category=c,labels=len(sub),worlds=len({r['scene'] for r in sub}),
                    episodes=len({(r['scene'],r['round'],r['episode']) for r in sub}),source_models=len({r['base'] for r in sub})))
                counts=Counter(r['expert_action'] for r in sub)
                for action,n in sorted(counts.items()):distributions.append(dict(arm=arm,seed=seed,category=c,action=action,queries=n))
    save_rows(out/'validation_metrics.csv',val);save_rows(out/'train_curves.csv',fits);save_rows(out/'budgets.csv',budgets)
    save_rows(out/'training_coverage.csv',coverage);save_rows(out/'expert_action_distribution.csv',distributions);save_rows(out/'verified_update_counts.csv',step_counts)
    save_json(out/'late_training_labels.json',late);save_rows(out/'late_training_label_summary.csv',late_summary)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,base in zip(axes.ravel(),cfg['models']):
        for arm in cfg['arms']:
            loss=np.stack(loss_series[(base,arm)]).mean(0)
            ax.plot(np.arange(64,2049),np.convolve(loss,np.ones(64)/64,mode='valid'),label=arm)
        for boundary in [512,1024,1536]:ax.axvline(boundary,color='gray',alpha=.2)
        ax.set(title=pretty(base),xlabel='Actual optimizer updates',ylabel='Cross entropy (64-update mean)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'figures/training_loss.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,base in zip(axes.ravel(),cfg['models']):
        for arm in cfg['arms']:
            for metric,style in [('success','-'),('collision','--')]:
                yy=[avg([r for r in val if r['strategy']==base+'_'+arm and int(r['round'])==phase],metric) for phase in range(5)]
                ax.plot(np.arange(5)*2880,yy,style,marker='o',ms=3,label=arm+' '+metric)
        ax.set(title=pretty(base),xlabel='Additional expert queries (shared pool)',ylabel='Validation rate',ylim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'figures/learning_curves.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(12,10))
    for i,seed in enumerate(cfg['training_seeds']):
        for arm in cfg['arms']:
            for base in ['BioTrainable','UnstructuredSmall']:
                for j,metric in enumerate(['success','collision']):
                    yy=[avg([r for r in val if r['strategy']==base+'_'+arm and int(r['seed'])==seed and int(r['round'])==phase],metric) for phase in range(5)]
                    axes[i,j].plot(np.arange(5)*512,yy,'-o',ms=2,label=pretty(base+'_'+arm))
                    axes[i,j].set(title=f'Seed {seed}: {metric}',ylim=(0,1),xlabel='Updates');axes[i,j].grid(alpha=.2)
    axes[0,0].legend(fontsize=6);fig.tight_layout();fig.savefig(out/'figures/learning_by_seed.png',dpi=150);plt.close(fig)
    return val,fits,budgets


def motion_diagnostics(out,data,cfg):
    diagnostics=[];by=defaultdict(dict)
    for r in data:
        by[(r['strategy'],r['seed'],r['scene'],r['variant'])][r['condition']]=r
    for identity,conditions in sorted(by.items()):
        if 'no_motion' not in conditions:continue
        strategy,seed,scene,variant=identity;traces={}
        for condition in ['full','no_motion']:
            p=trace_path(out,strategy,seed,'motion',condition,scene,variant);traces[condition]=read(p)['trajectory']
        n=min(len(v) for v in traces.values());a=traces['full'];b=traces['no_motion']
        different=[i for i in range(n) if a[i]['queued_action']!=b[i]['queued_action']]
        first=different[0] if different else None
        matched=first is not None and all(np.array_equal(np.asarray(a[first]['before'][k]),np.asarray(b[first]['before'][k])) for k in ['position','heading','motion','pending','obstacles','time'])
        diagnostics.append(dict(strategy=strategy,seed=seed,scene=scene,variant=variant,
            first_shared_state_action_changed=int(a[0]['queued_action']!=b[0]['queued_action']),
            any_matched_state_action_changed=int(matched),first_action_difference_s=None if first is None else a[first]['before']['time'],
            common_prefix_length=n,trajectory_action_difference_fraction=float(np.mean([a[i]['queued_action']!=b[i]['queued_action'] for i in range(n)])),
            full_success=conditions['full']['success'],no_motion_success=conditions['no_motion']['success'],
            full_collision=conditions['full']['collision'],no_motion_collision=conditions['no_motion']['collision']))
    save_rows(out/'motion_action_diagnostics.csv',diagnostics)
    comparisons=[]
    for strategy in sorted({r['strategy'] for r in diagnostics}):
        paired_rows=[dict(r,strategy=r['strategy']+'_'+r['condition']) for r in data if r['strategy']==strategy]
        for metric in ['success','collision','timeout']:
            comparisons.append(paired(paired_rows,strategy+'_full',strategy+'_no_motion',metric))
    save_rows(out/'motion_ablation_paired.csv',comparisons)
    # Shared-current-image first action differs between toward and away: history-dependent evidence.
    direction=[]
    full=[r for r in data if r['condition']=='full' and r['strategy']!='Oracle']
    for strategy in sorted({r['strategy'] for r in full}):
        for seed in cfg['training_seeds']:
            for scene in sorted({r['scene'] for r in full if r['strategy']==strategy and int(r['seed'])==seed}):
                trace=[]
                for variant in ['toward','away']:trace.append(read(trace_path(out,strategy,seed,'motion','full',scene,variant))['trajectory'])
                direction.append(dict(strategy=strategy,seed=seed,scene=scene,first_action_toward=trace[0][0]['queued_action'],first_action_away=trace[1][0]['queued_action'],
                    same_picture_action_changed=int(trace[0][0]['queued_action']!=trace[1][0]['queued_action'])))
    save_rows(out/'motion_same_picture_actions.csv',direction)
    return diagnostics,direction,comparisons


def examples(out,main,world):
    baseline={};counter=[]
    for scene in read(out/'sealed_test_scenes.json'):
        env=DynamicWorld(scene,world);result=env.step(7)
        for _ in range(1,world['policy_steps']):
            result=env.step(0)
            if result['success'] or result['collision']:break
        terminal_gap=np.linalg.norm(env.obstacles-env.position,axis=1)-env.radii-world['robot_radius']
        contact_indices=np.flatnonzero((terminal_gap<=0)&(np.linalg.norm(env.velocities,axis=1)>.01)).tolist() if result['collision'] else []
        moving_contact=bool(contact_indices)
        baseline[str(scene['seed'])]=dict(collision=bool(result['collision']),moving_contact=moving_contact,moving_contact_indices=contact_indices)
        counter.append(dict(scene=scene['seed'],success=int(result['success']),collision=int(result['collision']),moving_contact=moving_contact,timeout=int(not result['success'] and not result['collision']),duration_s=env.time))
    save_rows(out/'nonreactive_straight_counterfactual.csv',counter)
    order={b+'_Curriculum':i for i,b in enumerate(['BioTrainable','UnstructuredSmall','MOMENT','BioScrambled'])}
    candidates=sorted([r for r in main if r['strategy'] in order],key=lambda r:(order[r['strategy']],int(r['seed']),int(r['scene'])))
    chosen={};active_counts=Counter();ordinary_success=None
    for row in candidates:
        path=trace_path(out,row['strategy'],row['seed'],'main','clean',row['scene'])
        obj=read(path);trajectory=obj['trajectory'];scene=obj['scene']
        moving=bool(np.linalg.norm(np.asarray(scene['velocity']),axis=1).max()>.01)
        positions=np.array([t['after']['position'] for t in trajectory]);goal=np.array(scene['goal']);goal=goal/np.linalg.norm(goal)
        deviation=float(np.max(np.abs(positions[:,0]*goal[1]-positions[:,1]*goal[0])))
        verified_turn=None;actual_entry=None
        if int(row['success']) and moving and baseline[row['scene']]['moving_contact'] and deviation>.15:
            for i,t in enumerate(trajectory):
                if not (t['current_moving_corridor_clear'] and t['queued_action'] in [1,2,3,4]):continue
                state=t['before'];p=np.array(state['position']);heading=state['heading'];forward=np.array([np.cos(heading),np.sin(heading)]);right=np.array([-forward[1],forward[0]])
                objects=np.array(state['obstacles']);moving_mask=np.linalg.norm(state['obstacle_velocities'],axis=1)>.01
                gap=np.min(np.linalg.norm(objects-p,axis=1)-np.array(scene['radii'])-world['robot_radius'])
                if gap<=.35:continue
                for future in trajectory[i+1:i+21]:
                    relative=np.array(future['before']['obstacles'])-p
                    occupied=(np.abs(relative@right)-np.array(scene['radii'])-world['robot_radius']<=0)&(relative@forward>0)&moving_mask&np.isin(np.arange(len(scene['radii'])),baseline[row['scene']]['moving_contact_indices'])
                    if np.any(occupied):verified_turn=state['time'];actual_entry=future['before']['time'];break
                if verified_turn is not None:break
        active=bool(verified_turn is not None)
        active_counts[row['strategy']]+=active
        outcome='success' if int(row['success']) else ('collision' if int(row['collision']) else 'timeout')
        item=dict(path=str(path.relative_to(out)),metric=row,active_proxy=active,nonreactive_straight_collision=baseline[row['scene']],max_lateral_deviation_m=deviation,
            verified_turn_s=verified_turn,actual_moving_corridor_entry_s=actual_entry,lead_s=None if actual_entry is None else actual_entry-verified_turn)
        if outcome=='success' and ordinary_success is None:ordinary_success=item
        if outcome=='success' and not active:continue
        if outcome not in chosen:chosen[outcome]=item
    if 'success' not in chosen and ordinary_success is not None:chosen['success']=ordinary_success
    active_count=active_counts['BioTrainable_Curriculum']
    save_json(out/'trajectory_examples.json',dict(selection='first active success by fixed Bio/Small/MOMENT/Scrambled, seed, world order; ordinary success fallback explicitly unverified; first Bio collision/timeout',
        active_bio_curriculum_successes=active_count,active_by_strategy=dict(active_counts),examples=chosen))
    fig,axes=plt.subplots(2,3,figsize=(14,7.5))
    for j,outcome in enumerate(['success','collision','timeout']):
        if outcome not in chosen:
            axes[0,j].text(.1,.5,'No qualifying '+outcome,transform=axes[0,j].transAxes);continue
        obj=read(out/chosen[outcome]['path']);trace=obj['trajectory'];scene=obj['scene'];pos=np.array([r['before']['position'] for r in trace]+[trace[-1]['after']['position']])
        objects=np.array([r['before']['obstacles'] for r in trace]);axes[0,j].plot(pos[:,0],pos[:,1],'b-',label='Robot')
        for k,radius in enumerate(scene['radii']):
            axes[0,j].plot(objects[:,k,0],objects[:,k,1],'r:',alpha=.7)
            axes[0,j].add_patch(Circle(objects[0,k],radius+world['robot_radius'],fill=False,color='gray',alpha=.5))
        axes[0,j].scatter(*scene['goal'],marker='*',s=90,color='green');axes[0,j].set_aspect('equal',adjustable='datalim')
        title=pretty(chosen[outcome]['metric']['strategy'])+' '+outcome
        if outcome=='success' and not chosen[outcome]['active_proxy']:title+=' (anticipation unverified)'
        axes[0,j].set(title=f'{title}\nseed {chosen[outcome]["metric"]["seed"]}, world {scene["seed"]}',xlabel='World x (m)',ylabel='World y (m)');axes[0,j].grid(alpha=.2)
        time=np.array([r['before']['time'] for r in trace]);axes[1,j].plot(time,[r['requested'][0] for r in trace],label='Queued v')
        axes[1,j].plot(time,[r['measured'][0] for r in trace],label='Measured v');axes[1,j].plot(time,[r['minimum_swept_gap'] for r in trace],label='Swept gap')
        if chosen[outcome]['verified_turn_s'] is not None:
            axes[1,j].axvline(chosen[outcome]['verified_turn_s'],color='blue',ls=':',label='Early turn')
            axes[1,j].axvline(chosen[outcome]['actual_moving_corridor_entry_s'],color='red',ls=':',label='Actual corridor entry')
        axes[1,j].set(xlabel='Time (s)',ylabel='m/s or m');axes[1,j].grid(alpha=.2);axes[1,j].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'figures/trajectory_examples.png',dpi=150);plt.close(fig)
    return chosen,active_count


def motion_figure(out,data):
    selected=None
    for scene in sorted({r['scene'] for r in data},key=int):
        part=[r for r in data if r['strategy']=='BioTrainable_Curriculum' and r['seed']=='41' and r['scene']==scene and r['variant']=='toward']
        d={r['condition']:r for r in part}
        if selected is None:selected=scene
        if int(d['full']['success']) and not int(d['no_motion']['success']):selected=scene;break
    fig,axes=plt.subplots(2,2,figsize=(11,8));paths=[]
    for i,variant in enumerate(['toward','away']):
        for condition,color in [('full','#287dba'),('no_motion','#c56a30')]:
            path=trace_path(out,'BioTrainable_Curriculum',41,'motion',condition,selected,variant).relative_to(out);obj=read(out/path);trace=obj['trajectory'];paths.append(str(path))
            pos=np.array([r['before']['position'] for r in trace]+[trace[-1]['after']['position']]);label=condition+': '+('goal' if int(obj['metric']['success']) else ('collision' if int(obj['metric']['collision']) else 'timeout'))
            axes[i,0].plot(pos[:,0],pos[:,1],color=color,label=label)
            time=[r['before']['time'] for r in trace];axes[i,1].plot(time,[r['measured'][0] for r in trace],color=color,label=condition+' measured v')
            axes[i,1].plot(time,[r['requested'][1] for r in trace],color=color,ls=':',label=condition+' queued yaw')
            if condition=='full':
                objects=np.array([r['before']['obstacles'] for r in trace]);axes[i,0].plot(objects[:,0,0],objects[:,0,1],'r--',label='Moving obstacle')
                axes[i,0].scatter(*obj['scene']['goal'],marker='*',s=80,color='green')
        axes[i,0].set(title=f'{variant}: same current picture, opposite past',xlabel='World x (m)',ylabel='World y (m)');axes[i,0].set_aspect('equal',adjustable='datalim')
        axes[i,1].set(title=f'World {selected}, seed 41',xlabel='Physical time (s)',ylabel='m/s or rad/s')
        for ax in axes[i]:ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'figures/motion_case.png',dpi=150);plt.close(fig)
    save_json(out/'motion_case.json',dict(scene=selected,seed=41,selection='first toward full-success/no-motion-failure pair; otherwise first base world',files=paths))


def report(out):
    assert (out/'evaluation_complete.json').exists();cfg=read(out/'config.json');world=read(out/'world.json');data=rows(out/'episode_metrics.csv');evaluation=read(out/'evaluation_complete.json')
    main=[r for r in data if r['mode']=='main'];motion=[r for r in data if r['mode']=='motion'];ood=[r for r in data if r['mode']=='ood']
    summary=aggregate(main,['strategy']);category=aggregate(main,['strategy','category']);motion_summary=aggregate(motion,['strategy','condition','variant']);ood_summary=aggregate(ood,['strategy','condition'])
    save_rows(out/'summary.csv',summary);save_rows(out/'category_metrics.csv',category);save_rows(out/'motion_metrics.csv',motion_summary);save_rows(out/'ood_metrics.csv',ood_summary)
    comparisons=[]
    choices=[(b+'_Curriculum',b+'_Mixed') for b in cfg['models']]+[('BioTrainable_Curriculum',b+'_Curriculum') for b in cfg['models'] if b!='BioTrainable']
    choices += [('BioTrainable_Curriculum','BioTrainable_Static'),('BioTrainable_Mixed','BioTrainable_Static')]
    for a,b in choices:
        for metric in ['success','collision','timeout']:comparisons.append(paired(main,a,b,metric))
    save_rows(out/'paired_comparisons.csv',comparisons)
    dynamic_only=[r for r in main if r['category']!='static']
    save_rows(out/'dynamic_only_summary.csv',aggregate(dynamic_only,['strategy']))
    dynamic_pairs=[paired(dynamic_only,'BioTrainable_Curriculum','BioTrainable_Mixed',metric) for metric in ['success','collision']]
    save_rows(out/'dynamic_only_paired.csv',dynamic_pairs)
    category_pairs=[]
    for category_name in CATEGORIES:
        sub=[r for r in main if r['category']==category_name]
        for metric in ['success','collision']:
            category_pairs.append(dict(category=category_name,**paired(sub,'BioTrainable_Curriculum','BioTrainable_Mixed',metric)))
    save_rows(out/'category_paired.csv',category_pairs)
    val,fits,budgets=training(out,cfg);diagnostics,direction,motion_pairs=motion_diagnostics(out,motion,cfg);chosen,active_count=examples(out,main,world)
    late_labels=read(out/'late_training_labels.json')
    motion_figure(out,motion)
    active_counts=read(out/'trajectory_examples.json')['active_by_strategy']
    teacher_success={r['scene'] for r in main if r['strategy']=='Oracle' and int(r['success'])}
    recoverable=[]
    for label,include in [('teacher_success',True),('teacher_failed',False)]:
        part=[r for r in main if (r['scene'] in teacher_success)==include];recoverable+= [dict(subset=label,**r) for r in aggregate(part,['strategy'])]
    save_rows(out/'teacher_conditioned_metrics.csv',recoverable)
    ood_pairs=[];ood_scenes={r['scene'] for r in ood}
    clean=[r for r in main if r['scene'] in ood_scenes];save_rows(out/'ood_matched_clean.csv',aggregate(clean,['strategy']))
    for condition in sorted({r['condition'] for r in ood}):
        part=[r for r in ood if r['condition']==condition]
        for metric in ['success','collision']:
            ood_pairs.append(dict(condition=condition,**paired(part,'BioTrainable_Curriculum','BioTrainable_Mixed',metric)))
    save_rows(out/'ood_paired.csv',ood_pairs)
    fig,ax=plt.subplots(figsize=(12,6));names=[r['strategy'] for r in summary];x=np.arange(len(names));bottom=np.zeros(len(names))
    for metric,color in [('success','#26885c'),('collision','#c95750'),('timeout','#bdaf78')]:
        values=np.array([r[metric] for r in summary]);ax.bar(x,values,bottom=bottom,label=metric,color=color);bottom+=values
    ax.set_xticks(x,[pretty(n) for n in names],rotation=40,ha='right',fontsize=8);ax.set(ylim=(0,1),ylabel='Episode fraction',title='180 independent base worlds; students averaged over 3 seeds');ax.legend();fig.tight_layout();fig.savefig(out/'figures/outcomes.png',dpi=160);plt.close(fig)
    main_s=next(r for r in comparisons if r['left']=='BioTrainable_Curriculum' and r['right']=='BioTrainable_Mixed' and r['metric']=='success')
    main_c=next(r for r in comparisons if r['left']=='BioTrainable_Curriculum' and r['right']=='BioTrainable_Mixed' and r['metric']=='collision')
    target=bool(main_s['difference']>=.1 and main_c['ci_high']<=.05);positive=bool(main_s['ci_low']>0 and main_c['ci_high']<=.05)
    motion_bio=[r for r in motion_pairs if r['left']=='BioTrainable_Curriculum_full'];m_success=next(r for r in motion_bio if r['metric']=='success');m_collision=next(r for r in motion_bio if r['metric']=='collision')
    decision=dict(engineering_target_met=target,arrival_ci_positive_and_collision_noninferior=positive,
        primary_success=main_s,primary_collision=main_c,motion_removal_success=m_success,motion_removal_collision=m_collision,
        active_turn_success_proxy_count=active_count,test_worlds=180,training_models=36,completed_updates=len(fits)*512,evaluation_episodes=evaluation['episodes'],metric_rows=len(data),
        ordering_only_effect_identified=False,connectome_unique_advantage_established=False)
    save_json(out/'decision.json',decision)
    endpoint_table=table(['模型/训练','到达','碰撞','超时','停车秒','均速m/s'],[[pretty(r['strategy']),pct(r['success']),pct(r['collision']),pct(r['timeout']),f'{r["stationary_s"]:.2f}',f'{r["mean_speed"]:.3f}'] for r in summary])
    pair_table=table(['左−右','指标','差与95%世界配对区间'],[[pretty(r['left'])+' − '+pretty(r['right']),r['metric'],ci_text(r)] for r in comparisons])
    gate_rows=rows(out/'teacher_gate.csv');gate_table=[]
    for split in ['gate','validation']:
        for teacher in ['legacy','predictive']:
            part=[r for r in gate_rows if r['split']==split and r['teacher']==teacher]
            gate_table.append([split,teacher,len(part),pct(avg(part,'success')),pct(avg(part,'collision')),pct(avg(part,'timeout'))])
    bio_motion=[r for r in motion_summary if r['strategy']=='BioTrainable_Curriculum']
    bio_ood=[r for r in ood_summary if r['strategy'] in ['BioTrainable_Curriculum','BioTrainable_Mixed']]
    bio_category=[r for r in category if r['strategy'] in ['BioTrainable_Curriculum','BioTrainable_Mixed']]
    selected=[]
    for arm in cfg['arms']:
        for seed in cfg['training_seeds']:
            for base,phase in read(out/f'selected_{arm}_{seed}.json').items():selected.append([pretty(base+'_'+arm),seed,phase])
    bio_diag=[r for r in diagnostics if r['strategy']=='BioTrainable_Curriculum'];bio_dir=[r for r in direction if r['strategy']=='BioTrainable_Curriculum']
    motion_control_table=[]
    for base in cfg['models']:
        strategy=base+'_Curriculum';full=[r for r in motion if r['strategy']==strategy and r['condition']=='full'];removed=[r for r in motion if r['strategy']==strategy and r['condition']=='no_motion']
        delta=next(r for r in motion_pairs if r['left']==strategy+'_full' and r['metric']=='success')
        changed=[r for r in diagnostics if r['strategy']==strategy]
        motion_control_table.append([pretty(base),pct(avg(full,'success'))+'/'+pct(avg(full,'collision')),pct(avg(removed,'success'))+'/'+pct(avg(removed,'collision')),ci_text(delta),pct(avg(changed,'any_matched_state_action_changed'))])
    latency=rows(out/'latency.csv')
    evaluation=read(out/'evaluation_complete.json');teacher=next(r for r in summary if r['strategy']=='Oracle')
    text=f'''# FlyNav v0.3 Dynamic Obstacle Curriculum DAgger 正式报告

本批完成三训练策略×四架构×三种子，36模型各2048更新，共{len(fits)*512}实际优化步；120新训练基础世界、24固定验证世界、180新主测试世界（六类各30），另12个运动关键反事实世界、8类同源小样本OOD。实际执行{evaluation['episodes']}条评价episode、{len(data)}条策略指标行，学生在线教师查询/接管均0。全部统计来自本目录；历史报告仅作背景。

同架构同种子若多个训练臂最终都选r0，逐张量核实权重相同后只执行一次确定性评价，其他组显式引用；evaluation_aliases.json和逐行trace_strategy/evaluation_reused_from记录真实轨迹来源，replayed_this_group=0不产生额外交互成本或独立样本。未复制伪造新轨迹，所有组仍在完全相同世界比较。

**主结论：工程目标{'达到' if target else '未达到'}；到达率统计改善且碰撞区间满足非劣约束：{'是' if positive else '否'}。** Bio Curriculum−Mixed到达{ci_text(main_s)}；碰撞{ci_text(main_c)}。预定目标为到达点增至少10个百分点、碰撞95%上界≤+5；小于该目标的效应与不确定性另见区间，不用“未显著”宣称等价。

## 1. 原系统能力与实际扩展

原环境约1/3种子有一物体以0.12m/s横移，fast仅速度翻倍；其余物体静态，旧教师已做2.4秒恒速外推。本轮不是从纯静态首次加入动态。纹理随机化限于障碍表面相位，背景墙纹理形式仍沿用旧实现，不能将本批外推为任意背景泛化。新增接近/斜接近、横穿、同向超越、平滑转向变速、多个移动障碍，并保留静态。速度峰值为机器人0.7m/s的easy0.2–0.4、medium0.4–0.7、hard0.7–1.0倍；转向/变速有界、位置连续，无接触时自动避让。真实接触用5×0.02秒相对扫掠线段。

旧Standard在这些新物理世界上的实际迁移成绩见PriorStandard行；其训练预算/教师不同，仅是迁移参照。历史28.9%/50.0%与Recovery36.7%/38.1%不混入新配对。旧Recovery15%采样未沿用，所有失败证据保留。

## 2. 教师闸门与信息差

{table(['分组','教师','世界数','到达','碰撞','超时'],gate_table)}

预测教师使用当前完整几何、障碍速度、机器人实测状态与待执行队列，2.8秒时域，27条合法先转/等待后前进候选；不使用真实未来正弦命令。以扫掠最小间隙、运动不确定裕量、目标进展/朝向与停滞代价择动作。0.05秒预测近似0.02秒执行，实际闸门在真实延迟下运行。主测试Oracle到达{pct(teacher['success'])}、碰撞{pct(teacher['collision'])}、超时{pct(teacher['timeout'])}；仍保留全部失败。Oracle有特权信息，不能作为等视觉学生的算法成绩。

## 3. 同预算闭环主终点

{endpoint_table}

![联合终点](figures/outcomes.png)

到达/碰撞/超时互斥；碰撞即终止所以每episode次数0/1。停车为实测前速绝对值<0.05m/s；低碰撞若伴随超时增加不算进步。路径效率仅到目标区域欧氏下界/实际路径，不称SPL。原始每世界三种子与完整实际轨迹见episode_metrics.csv和final/trajectories。

排除静态类别后的150动态世界作为次要分析，Bio Curriculum−Mixed到达{ci_text(dynamic_pairs[0])}、碰撞{ci_text(dynamic_pairs[1])}；主比较仍为预定180世界，不用这个子集替换主终点。所有策略动态子集成绩见dynamic_only_summary.csv。

{pair_table}

先每世界平均三个训练种子，再1000次同世界配对bootstrap；种子、相邻帧与同源扰动不当独立世界。区间条件于三个种子，不充分估计总体训练种子方差；跨类别/跨模型均为探索性，未作多重确认。是否支持真实结构需共同联合终点，单个显著差或最好的点值不自动证明真实连接机制。既有BioScrambled同时打乱LC4空间对应和局部方向对应，因此它不是只改变LC4连接的干净单变量消融；本轮不修改该网络，解释时保留归因限制。LC4的解剖q未标定相机角度，DNp02/DNp11不等于左右转向；真实来源限LC4输入核/身份/计数与LC4→DN，局部方向、视觉投影、融合和动作映射均为文献启发/工程实现。

## 4. 训练、覆盖、预算与选择

每臂种子：120世界各128真实步/96有效教师标签，合计15360步/11520标签；四轮每轮3840/2880。终止后合法初态复位并清前端，新episode分开；达到标签限额后仅学生运行剩余交互步，不偷加查询。四学生轮转贡献，同臂同种子共享并集，全部架构同一抽样随机种子。原专家11905帧为共用历史成本，旧标签来自旧教师，不能当新教师额外标签。新池只含新教师标签。预算、动作分布和实际分组覆盖见budgets.csv、expert_action_distribution.csv、training_coverage.csv。

真实采集日志中，有{len(late_labels)}个已查询状态在本拍执行旧pending时发生接触；新入队标签无法改变该拍，单列late_training_labels.json及分组汇总，全部保留。这是当前一拍不可干预的下界，不等于整条轨迹/状态绝对不可解；未对全部访问状态穷举教师恢复上限，也不将教师失败自动删掉。

Mixed每轮静态30%+动态70%，easy/medium/hard固定混合；Curriculum静态60/46.7/33.3/30%，难度easy→easy/medium→medium→medium/hard；Static新增采集仅静态；共同BC热启动与旧专家池仍有原有动态经验，不是从零纯静态训练。最终类别比例相同但全课程累计分布/难度组成不同，无Same-Pool-Shuffled，因此是整套训练方案净效应，不是纯排序效应。每世界标签前缀截断可能限制后段覆盖，重复复位也不增加独立支持。

BC初始化为相同历史r0，网络/前端/动作/延迟、归一化不改，AdamW每轮512更新，batch64、lr.001、wd.001；Standard25%旧/75%新且源内首帧/其他各半。风险头不参与损失。每个模型的2048条真实训练记录已核实，所有轮次checkpoint保留。验证24固定世界，r0–4等次，碰撞不超自身r0者中优先到达，再低碰撞/超时/停车；包含r0，不用测试择模。所选0轮的组最终使用历史BC权重：即便它展示运动输入使用或主动避让，也不能归于本轮课程更新；应把未找到满足验证约束的新策略与“训练未执行”区分。

![学习曲线](figures/learning_curves.png)
![各种子曲线](figures/learning_by_seed.png)
![实际逐步训练损失](figures/training_loss.png)

{table(['模型','种子','所选轮'],selected)}

## 5. 时序运动是否改变行动

12独立反事实世界，每个toward/away版本在1秒暖启动后当前图像/障碍位置/合法机器人状态完全相同，但真实过去视频与当前速度相反；motion_bank_interface_audit.json逐对记录误差。相同过去视频用于合法运动移除：完整前端照常工作，再置零运动派生通道，保留外观、context与有效性标记，不用非法单帧输入。有效性仍可能带间接时序线索，因此不是彻底删除一切时序信息。

{table(['Bio Curriculum输入','方向','到达','碰撞','超时'],[[r['condition'],r['variant'],pct(r['success']),pct(r['collision']),pct(r['timeout'])] for r in bio_motion])}

Bio Curriculum full−no_motion到达{ci_text(m_success)}、碰撞{ci_text(m_collision)}；按12基础世界聚类，两个方向不视为24独立世界。完整与移除输入在共享起点第一动作发生变化的比例为{pct(avg(bio_diag,'first_shared_state_action_changed'))}。同当前画面、相反过去的toward/away第一动作不同占{pct(avg(bio_dir,'same_picture_action_changed'))}。后续动作差同时含不同控制引起的状态分化，不能全归因于纯历史效应。所有架构诊断见motion_action_diagnostics.csv、motion_same_picture_actions.csv、motion_ablation_paired.csv。

沿完整/移除运动的每对轨迹查找最早入队动作差，并核实该刻机器人/障碍/队列/时间仍完全相同，Bio Curriculum有{pct(avg(bio_diag,'any_matched_state_action_changed'))}的轨迹对出现这种匹配状态下的动作变化；首次差异时刻逐条保留。它能说明运动派生输入改变行动；之后的差异则混入了控制导致的状态分化，不能重复当作独立历史效应。

{table(['Curriculum模型','完整输入到达/碰撞','移除运动到达/碰撞','到达差95%世界区间','匹配状态动作改变'],motion_control_table)}

这些证据可证明/反驳行动依赖运动派生信息，但不直接证明内部表征准确预测未来位置。是否改善动态安全到达仍看完整闭环。非反应直行在同一真实动态世界的反事实另存nonreactive_straight_counterfactual.csv，不作为额外独立测试样本。

![运动反事实与动作](figures/motion_case.png)

运动例取种子41中首个toward在完整输入成功、移除运动未成功的基础世界；若无则取首个基础世界并明确展示失败。两个方向起点当前图像相同，图中控制后的轨迹/图像会因动作不同而分化，不能把整段都称匹配当前画面。

## 6. 类别、教师可行性与OOD

{table(['策略','类别','到达','碰撞','超时'],[[pretty(r['strategy']),r['category'],pct(r['success']),pct(r['collision']),pct(r['timeout'])] for r in bio_category])}

教师到达世界{len(teacher_success)}/180，其余也保留；按教师成功/失败分组见teacher_conditioned_metrics.csv，教师失败不等于数学不可解。主表不只选教师可解样本。

停车分组在轨迹结束后离线计算：用原一拍延迟、线加速度和速度上限预测恢复直行，并将物体按当前速度外推2秒，间隙<0.1米视为直行受阻。necessary/unnecessary字段只是直行受阻/可直行时停车代理，不证明全局上必须等待，也不把一直停住时原地无碰撞当可通行。

各轮真实类别/难度比例见scenario_distribution.csv。difficult_negative是第一个目标物体的构造抽签，不是世界安全标签；multiple其他物体仍可危险。static保留首个路径阻塞物体，安全接近来自侧向物体/绕行后状态，没有保证完全无阻静态世界；该覆盖限制见negative_construction_semantics.md，不以抽签数冒充独立安全负例支持。

{table(['策略','OOD','到达','碰撞','超时'],[[pretty(r['strategy']),r['condition'],pct(r['success']),pct(r['collision']),pct(r['timeout'])] for r in bio_ood])}

OOD每类仅1个hard基础世界、共6，八条件共用同子集；对应clean见ood_matched_clean.csv，不能同180世界总体直接作退化差。速度×1.6使hard峰速0.784–1.12m/s，高于训练上限；瞬时速度受平滑调制。方向+0.65rad是分布变化，部分实际方向可能与其他训练类别重叠，不冒称所有角度严格未见；转向幅度/频率变化、多障碍密度×2与四视觉扰动独立列示。小样本区间粗，只作诊断，不用于调参。封存时发现最早6世界全easy，速度乘1.6仍不越训练范围，已在任何学生分数前改为每类首个hard（索引12–17），原协议与修正均保留。

## 7. 实际成功/失败与主动性

![真实动态轨迹](figures/trajectory_examples.png)

Bio Curriculum全部成功中，有{active_count}条同时满足：确有移动障碍、同世界非反应直行发生移动物体接触（终止间隙≤0且实际在动）、轨迹侧偏>0.15米、在当前移动物体走廊尚空且gap>0.35时选择前进转向，并在未来2秒真实物体轨迹中验证其进入当时走廊。该筛选排除了单凭障碍让路即可直行成功的解释，但仍只是行动证据，不是内部精确未来预测或LC4因果机制证明。实际案例来源与主动性状态见trajectory_examples.json。图中物体虚线是真实时序路径，圆仅初始膨胀半径。

图中主动成功按预先固定的Bio/Small/MOMENT/Scrambled Curriculum、种子、世界顺序搜索，来源标在图题；碰撞/超时优先Bio首例。若所有架构均无符合条件的成功，展示首个普通成功并标明预判未经验证，不补造主动性。逐策略合格轨迹数为{active_counts}，不是额外独立世界数。

## 8. 资源、可复现性与结论范围

实际评价环境步{evaluation['environment_steps']}、墙钟{evaluation['wall_seconds']/60:.1f}分钟（并行、含写盘；不含训练）。学生在线教师查询0，参考Oracle查询单列evaluation_complete.json；训练监督103680条总查询、138240交互步为9个臂种子共享池成本，不可每架构重复称私有低成本。模型注册参数、固定buffer、冻结/未用风险头均见train_curves.csv/latency.csv，不把未裁剪前端或未用头隐藏。所有并行作业后独立CPU单线程两世界、种子41测得输入到动作时延，含渲染/前端/历史/网络，物理更新另列，不能当硬件部署时延或理论FLOPs。

{table(['Curriculum模型','可训参数','冻结参数','固定buffer元素','输入→动作p50/p95 ms','物理p50 ms'],[[pretty(r['strategy']),r['trainable'],r['frozen_parameters'],r['fixed_buffer_elements'],f"{float(r['p50_ms']):.2f}/{float(r['p95_ms']):.2f}",f"{float(r['physics_p50_ms']):.3f}"] for r in latency])}

主目标{'GO' if target else 'NO-GO'}；生物独特机制未由本报告自动确立。网络性能、运动输入的使用和真实结构增益是三个不同问题。若所有模型闭环差而教师好，应优先诊断运动可观测性、视觉到教师信息差、标签前缀覆盖与控制延迟；不回到手工静态LPLC2调参、堆大网络或多巴胺。明确研究判断与下一步见interpretation.md；运行命令和全部成本见execution.md。原始配置、封存世界、模型每轮权重、源码与失败记录全部保留。
'''
    (out/'report.md').write_text(text,encoding='utf-8')
    shutil.copy2(Path(__file__),out/'code/dynamic_report.py')
    save_json(out/'report_complete.json',dict(training_models=36,updates=len(fits)*512,evaluation_episodes=evaluation['episodes'],metric_rows=len(data),engineering_target_met=target,primary_difference=main_s['difference']))
    print('REPORT',decision,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();report(ROOT/a.out)
