"""Frozen E0 evaluation helpers and read-only statistics; no model selection."""
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['task_cost','early_heading_iae','late_heading_iae','early_speed_iae','late_speed_iae',
    'heading_mae','speed_mae','response_delay','response_censored','mechanical_work','activity_change',
    'mean_S','mean_P','P_below_02','fall','joint_pass','height_min','roll_pitch_max','missing_event_seconds',
    'change_early_heading_iae','change_late_heading_iae','change_early_speed_iae','change_late_speed_iae']
METRICS+=['directed_yaw_05','directed_yaw_15']
METRICS+=['tracking_samples','penalized_early_heading_iae','penalized_late_heading_iae',
    'penalized_early_speed_iae','penalized_late_speed_iae']
LABELS={'functional_original':'Functional old supervision','functional_repaired':'Functional repaired',
    'generic_repaired':'Generic recurrent','functional_ff':'Functional FF','generic_ff':'Generic FF',
    'generic_gru':'Generic GRU (170)','functional_compute_matched':'Old supervision, time matched',
    'functional_sequence_labels':'Sequence + activity labels','functional_forced_history':'Teacher-forced history'}


def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def table(frame,columns=None):
    f=frame[columns] if columns else frame
    lines=['| '+' | '.join(map(str,f.columns))+' |','|'+'|'.join(['---']*len(f.columns))+'|']
    for row in f.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{v:.5f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def paired_interval(frame,a,b,metric,confidence,seed=744901):
    cluster=frame.groupby(['method','seed','base_id'])[metric].mean()
    x=cluster.loc[a].unstack('base_id').sort_index().sort_index(axis=1)
    y=cluster.loc[b].unstack('base_id').reindex(index=x.index,columns=x.columns)
    delta=x.to_numpy(float)-y.to_numpy(float)
    rng=np.random.default_rng(seed);s,w=delta.shape
    si=rng.integers(s,size=(10000,s));wi=rng.integers(w,size=(10000,w))
    values=delta[si[:,:,None],wi[:,None,:]].mean((1,2))
    lo,hi=np.quantile(values,[(1-confidence)/2,(1+confidence)/2])
    return dict(reference=a,candidate=b,metric=metric,benefit=float(delta.mean()),
        low=float(lo),high=float(hi),confidence=confidence,seeds=s,base_worlds=w)


def budgets(out,methods,seeds):
    rows=[]
    for method in methods:
        for seed in seeds:
            d=out/'formal/models'/method/str(seed)
            record=json.loads((d/'complete.json').read_text())
            record['method']=method;record['seed']=seed
            history=pd.read_csv(d/'closed_history.csv')
            last=history.iloc[-1];earlier=history.iloc[max(0,len(history)-3)]
            record['tail_relative_best_improvement']=float((earlier.best_dev-last.best_dev)/max(earlier.best_dev,1e-12))
            rows.append(record)
    frame=pd.DataFrame(rows);frame.to_csv(out/'analysis/training_budget_by_fit.csv',index=False)
    return frame


def learning_plots(out,frame,methods,seeds):
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    for method in methods:
        histories=[]
        for seed in seeds:
            f=pd.read_csv(out/'formal/models'/method/str(seed)/'closed_history.csv')
            histories.append(f.set_index('round')['best_dev'])
        data=pd.concat(histories,axis=1)
        axes[0].plot(data.index,data.mean(1),label=LABELS[method])
        axes[0].fill_between(data.index,data.min(1),data.max(1),alpha=.06)
        own=frame[(frame.condition=='nominal')&(frame.method==method)].groupby(['budget','seed']).task_cost.mean().unstack()
        axes[1].plot(own.index,own.mean(1),'-o',label=LABELS[method])
    axes[0].set(title='Development learning (mean and seed range)',xlabel='Physical ES updates',ylabel='Best development task cost')
    axes[1].set(title='Frozen nominal confirmation checkpoints',xlabel='Physical ES budget',ylabel='Task cost')
    for ax in axes:ax.grid(alpha=.2)
    axes[1].legend(fontsize=7,loc='upper right')
    fig.savefig(out/'analysis/learning_curves.png',dpi=180);plt.close(fig)


def phase_plot(out,methods):
    files=sorted((out/'formal/confirmation').glob('phase_*.csv'))
    data=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    data.groupby(['condition','method','seed','phase_bin'])[['S','P','teacher_P','loaded']].mean().to_csv(out/'analysis/phase_by_seed.csv')
    chosen=[m for m in ('functional_original','functional_repaired','generic_repaired','generic_gru','functional_compute_matched') if m in methods]
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for ax,condition,field in zip(axes.ravel(),('nominal','nominal','traction','combined'),('S','P','P','P')):
        for method in chosen:
            part=data[(data.condition==condition)&(data.method==method)].groupby('phase_bin')[field].mean()
            ax.plot((part.index+.5)/12,part.values,'-o',ms=3,label=LABELS[method])
        if field=='P':
            ref=data[(data.condition==condition)&(data.method=='functional_repaired')].groupby('phase_bin').teacher_P.mean()
            ax.plot((ref.index+.5)/12,ref.values,'k--',label='Reference on repaired states')
        ax.set(title=f'{condition}: {field}',xlabel='Decision gait phase',ylabel='Raw activity');ax.grid(alpha=.2)
    axes[1,1].legend(fontsize=7)
    fig.savefig(out/'analysis/phase_recruitment.png',dpi=180);plt.close(fig)


def response_learning_plot(out,frame,methods):
    # Read-only exploratory explanation of the frozen learning curves.
    part=frame[(frame.condition=='nominal')&frame.family.isin(['turn_start','reversal','combined'])]
    fields=['early_heading_iae','late_heading_iae','early_speed_iae','late_speed_iae','directed_yaw_15','response_delay']
    grouped=part.groupby(['method','budget','seed'])[fields].mean()
    grouped.to_csv(out/'analysis/response_learning_by_seed.csv')
    fig,axes=plt.subplots(3,2,figsize=(13,11),layout='constrained')
    for ax,field in zip(axes.ravel(),fields):
        for method in methods:
            f=grouped.loc[method][field].unstack('seed')
            ax.plot(f.index,f.mean(1),'-o',ms=3,label=LABELS[method])
        ax.set(title=field,xlabel='Physical ES budget');ax.grid(alpha=.2)
    axes[0,0].set_ylabel('rad s');axes[0,1].set_ylabel('rad s')
    axes[1,0].set_ylabel('m');axes[1,1].set_ylabel('m')
    axes[2,0].set_ylabel('rad');axes[2,1].set_ylabel('s')
    axes[2,1].legend(fontsize=7)
    fig.suptitle('Frozen nominal turning families: tracking cost and actual response can diverge')
    fig.savefig(out/'analysis/response_learning.png',dpi=180);plt.close(fig)


def fixed_plot(out,case_id,methods,seeds):
    chosen=[m for m in ('functional_original','functional_repaired','generic_repaired','generic_gru') if m in methods]
    fig,axes=plt.subplots(5,1,figsize=(12,12),sharex=True,layout='constrained')
    pathfig,pathax=plt.subplots(figsize=(7,5),layout='constrained')
    for method in chosen:
        with np.load(out/'formal/confirmation/trajectories'/f'{method}_{seeds[0]}_{case_id}.npz') as z:
            t=z['sample_time'] if 'sample_time' in z else z['time']+.02;body=z['body']
            label=LABELS[method]
            axes[0].plot(t,body[:,5],label=label)
            axes[1].plot(t,body[:,6],label=label)
            axes[2].plot(t,z['raw_activity'][:,:,0].mean(1),label=label)
            axes[3].plot(t,z['raw_activity'][:,:,1].mean(1),label=label)
            axes[4].plot(t,body[:,2],label=label)
            pathax.plot(body[:,0],body[:,1],label=label)
            if method==chosen[0]:
                axes[0].plot(t,z['target_heading'],'k--',label='Heading target')
                axes[1].plot(t,z['target_speed'],'k--',label='Speed target')
    for ax,label in zip(axes,('Heading (rad)','Forward speed (m/s)','Mean S','Mean P','Height (m)')):
        ax.set_ylabel(label);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,ncol=2);axes[-1].set_xlabel('Simulation time (s)')
    fig.savefig(out/'analysis/fixed_case.png',dpi=180);plt.close(fig)
    pathax.set(xlabel='World x (m)',ylabel='World y (m)',title='Preselected combined-dynamics case')
    pathax.axis('equal');pathax.grid(alpha=.2);pathax.legend(fontsize=8)
    pathfig.savefig(out/'analysis/fixed_case_path.png',dpi=180);plt.close(pathfig)


def coordination_summary(out,methods,seeds):
    """Paired closed-loop activity changes; descriptive, not causal leg allocation."""
    cases=json.loads((out/'formal/confirmation/worlds.json').read_text())
    rows=[];trace_dir=out/'formal/confirmation/trajectories'
    for case in cases:
        if case['condition'] not in ('traction','combined'):continue
        nominal=case['id'].rsplit('_',1)[0]+'_nominal'
        change=next(e for e in case['changes'] if 'leg' in e)
        onset=change['time'];leg=change['leg'];healthy=[j for j in range(4) if j!=leg]
        for method in methods:
            for seed in seeds:
                with np.load(trace_dir/f'{method}_{seed}_{case["id"]}.npz') as z,np.load(trace_dir/f'{method}_{seed}_{nominal}.npz') as n:
                    valid=z['valid'].astype(bool)&n['valid'].astype(bool)
                    for left,right,label in ((0.,.5,'early'),(.5,1.5,'late')):
                        mask=valid&(z['time']>=onset+left)&(z['time']<onset+right)
                        if not mask.any():continue
                        delta=z['raw_activity'][mask]-n['raw_activity'][mask]
                        row=dict(method=method,seed=seed,base_id=case['base_id'],case_id=case['id'],
                            condition=case['condition'],window=label,affected_leg=leg,
                            affected_S_change=float(delta[:,leg,0].mean()),affected_P_change=float(delta[:,leg,1].mean()),
                            healthy_S_change=float(delta[:,healthy,0].mean()),healthy_P_change=float(delta[:,healthy,1].mean()),
                            healthy_activity_rms_change=float(np.sqrt((delta[:,healthy]**2).mean())),
                            forward_speed_change=float((z['body'][mask,6]-n['body'][mask,6]).mean()),
                            yaw_rate_change=float((z['body'][mask,11]-n['body'][mask,11]).mean()),
                            loaded_affected=float((z['normal_force'][mask,leg]>5).mean()))
                        rows.append(row)
    f=pd.DataFrame(rows);f.to_csv(out/'analysis/coordination_pairs.csv',index=False)
    f.groupby(['method','seed','condition','window']).mean(numeric_only=True).to_csv(out/'analysis/coordination_by_seed.csv')


def visualize(out,case_id,methods,seeds):
    # Passive replay only; does not select cases or count as independent tests.
    import torch
    from .control import Go2Plant
    from .e0_world import rollout,NumpyPolicy
    from .e0_models import METHODS,weights_numpy
    worlds=json.loads((out/'formal/confirmation/worlds.json').read_text())
    case=next(c for c in worlds if c['id']==case_id)
    rows=[]
    for method in ('functional_original','functional_repaired'):
        if method not in methods:continue
        rounds=json.loads((out/'formal_training_complete.json').read_text())['rounds']
        checkpoint=torch.load(out/'formal/models'/method/str(seeds[0])/f'closed_{rounds}.pt',weights_only=True,map_location='cpu')
        actor=NumpyPolicy(METHODS[method][0],weights_numpy(checkpoint['weights']))
        metric,_=rollout(actor,case,video=out/'analysis'/f'{method}_fixed_case.mp4')
        rows.append(dict(method=method,seed=seeds[0],case_id=case_id,**metric))
    save(out/'analysis/visualization_replays.json',rows)


def background(out,workers):
    import torch
    import time
    from concurrent.futures import ProcessPoolExecutor
    from .e0_workers import background_case
    from .e0_models import weights_numpy
    worlds=json.loads((out/'formal/confirmation/worlds.json').read_text())
    gains=json.loads((out/'reference_tuning/result.json').read_text())['selected_gains']
    tasks=[]
    for label,gain in [('reference_original',[1.8,.3,1.2,.046,.3]),('reference_tuned',gains)]:
        tasks.extend((label,0,c,None,gain) for c in worlds)
    old=out.parent/'go2_comparison_20261103_01/models/functional_memory'
    for seed in (801,802,803):
        weights=weights_numpy(torch.load(old/str(seed)/'es_selected.pt',weights_only=True,map_location='cpu'))
        tasks.extend(('historical_functional',seed,c,weights,None) for c in worlds)
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(background_case,tasks))
    pd.DataFrame(rows).to_csv(out/'formal/confirmation/background.csv',index=False)
    save(out/'formal/confirmation/background_complete.json',dict(episodes=len(rows),elapsed_wall_seconds=time.perf_counter()-start,
        physical_steps=sum(r['physical_steps'] for r in rows),training_or_model_selection=False,
        note='Historical seeds differ from the paired E0 seeds; reference gains were frozen in development.'))


def feedback_probe(out,workers):
    """Predeclared 640 episodes; no fitting or case selection from test outcomes."""
    import torch,time
    from concurrent.futures import ProcessPoolExecutor
    from .e0_models import weights_numpy
    from .e0_workers import feedback_probe_case
    formal=out/'formal';cfg=json.loads((out/'formal_training_complete.json').read_text())
    worlds=json.loads((formal/'confirmation/worlds.json').read_text())
    # Stop goals depend on measured heading: exclude this family to keep identical exogenous goals.
    cases=[c for c in worlds if c['condition'] in ('traction','combined') and c['family']!='turn_stop']
    tasks=[]
    for method in ('functional_original','functional_repaired'):
        for seed in cfg['seeds']:
            p=torch.load(formal/'models'/method/str(seed)/f'closed_{cfg["rounds"]}.pt',weights_only=True,map_location='cpu')
            tasks.extend((str(formal),method,seed,c,weights_numpy(p['weights'])) for c in cases)
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(feedback_probe_case,tasks))
    pd.DataFrame(rows).to_csv(formal/'confirmation/healthy_feedback_probe.csv',index=False)
    save(formal/'confirmation/healthy_feedback_probe_complete.json',dict(episodes=len(rows),
        independent_base_worlds=8,physical_steps=sum(r['physical_steps'] for r in rows),
        elapsed_wall_seconds=time.perf_counter()-start,no_training=True,
        interpretation='Necessity of healthy-leg closed-loop feedback; not proof of optimal allocation or causal efficacy of individual S/P channels. Nominal tape is a privileged diagnostic intervention, not a deployment policy.'))


def development_accounting(out):
    dev=out/'development'
    records=[json.loads(p.read_text()) for p in (dev/'models').glob('*/*/complete.json')]
    episodes=json.loads((dev/'reference_collection.json').read_text())+json.loads((dev/'dagger_collection.json').read_text())
    reference=json.loads((out/'reference_tuning/physical_episodes.json').read_text())
    with zipfile.ZipFile(dev/'formal_shared_pool_pilot.zip') as z:
        excluded=json.loads(z.read('excluded_attempt.json'))
        matched=json.loads(z.read('compute_matched_supervision.json'))
        discarded=[r for r in json.loads(z.read('dagger_collection.json')) if r['stage']=='dagger800']
    result=dict(development=dict(fits=len(records),supervised_updates=600*len(records),
        data_episodes=len(episodes),candidate_and_development_episodes=sum(r['candidate_episodes']+r['development_episodes'] for r in records),
        physical_steps=sum(r['physical_steps'] for r in records+episodes),
        teacher_queries=sum(r['teacher_queries'] for r in episodes),
        supervision_wall_seconds=json.loads((dev/'supervised_complete.json').read_text())['elapsed_wall_seconds'],
        search_wall_seconds=json.loads((dev/'closed_loop_complete.json').read_text())['elapsed_wall_seconds']),
        manual_reference=dict(episodes=len(reference),physical_steps=sum(r['physical_steps'] for r in reference),
            episode_wall_seconds_sum=sum(r['wall_seconds'] for r in reference),calls_are_not_neural_supervision=True),
        excluded_shared_pool_attempt=dict(discarded_student_episodes=len(discarded),
            discarded_student_teacher_queries=sum(r['teacher_queries'] for r in discarded),
            discarded_core_supervised_updates=6*5*800,
            discarded_extra_old_recipe_updates=5*(matched['actual_updates']-1200),
            discarded_supervised_group_seconds=excluded['discarded_supervised_group_seconds']+matched['topup_seconds'],
            completed_round0_dev_episodes=excluded['completed_round0_dev_episodes'],
            interrupted_candidate_episodes=None,
            note='Unflushed candidate episodes in the interrupted attempt are unknown. Do not present a fabricated exact whole-project interaction total. Independent prefix reused, not charged twice.'))
    save(out/'analysis/development_and_excluded_budget.json',result)
    return result


def analyze(out):
    out=Path(out);dest=out/'analysis';dest.mkdir(exist_ok=True)
    completion=json.loads((out/'formal/confirmation/complete.json').read_text())
    protocol=json.loads((out/'analysis_protocol.json').read_text())
    methods,seeds=completion['methods'],completion['seeds']
    frame=pd.read_csv(out/'formal/confirmation/metrics.csv');final=frame[frame.budget==completion['budgets'][-1]].copy()
    final.groupby(['condition','method'])[METRICS].mean().to_csv(dest/'summary_by_condition.csv')
    final.groupby(['method','seed'])[METRICS].mean().to_csv(dest/'by_seed.csv')
    final.groupby(['method','family'])[METRICS].mean().to_csv(dest/'by_task_family.csv')
    final[final.fall|~final.joint_pass].to_csv(dest/'failures_and_threshold_misses.csv',index=False)
    primary=[];secondary=[]
    for a,b in protocol['primary_comparisons']:
        primary.append(paired_interval(final,a,b,'task_cost',protocol['primary_confidence']))
        for condition in ('all','nominal','motor','traction','combined'):
            part=final if condition=='all' else final[final.condition==condition]
            for metric in ('task_cost','early_heading_iae','late_heading_iae','early_speed_iae','late_speed_iae','mean_P'):
                secondary.append(dict(condition=condition,**paired_interval(part,a,b,metric,.95)))
    for a,b in [('generic_ff','functional_ff'),('generic_gru','functional_repaired'),
                ('functional_sequence_labels','functional_repaired'),('functional_forced_history','functional_repaired')]:
        if a in methods:secondary.append(dict(condition='all',**paired_interval(final,a,b,'task_cost',.95)))
    save(dest/'primary_comparisons.json',primary);pd.DataFrame(secondary).to_csv(dest/'secondary_comparisons.csv',index=False)
    budget=budgets(out,methods,seeds)
    learning_plots(out,frame,methods,seeds);phase_plot(out,methods);fixed_plot(out,protocol['fixed_visualization_case'],methods,seeds)
    response_learning_plot(out,frame,methods)
    coordination_summary(out,methods,seeds)
    probe=pd.read_csv(out/'formal/confirmation/healthy_feedback_probe.csv')
    paired=probe.merge(final,on=['method','seed','case_id','base_id','condition','family'],suffixes=('_clamped','_closed'))
    paired['clamp_cost_increase']=paired.task_cost_clamped-paired.task_cost_closed
    for field in ('change_early_heading_iae','change_late_heading_iae','change_early_speed_iae','change_late_speed_iae','mechanical_work','fall'):
        paired['clamp_'+field+'_increase']=paired[field+'_clamped'].astype(float)-paired[field+'_closed'].astype(float)
    paired.to_csv(dest/'healthy_feedback_probe_pairs.csv',index=False)
    probe_fields=['clamp_cost_increase','task_cost_clamped','task_cost_closed']+['clamp_'+f+'_increase' for f in
        ('change_early_heading_iae','change_late_heading_iae','change_early_speed_iae','change_late_speed_iae','mechanical_work','fall')]
    probe_summary=paired.groupby(['method','condition'])[probe_fields].mean().reset_index()
    probe_summary.to_csv(dest/'healthy_feedback_probe_summary.csv',index=False)
    probe_interval=paired_interval(paired,'functional_repaired','functional_original','clamp_cost_increase',.95)
    save(dest/'healthy_feedback_probe_interval.json',probe_interval)
    pd.DataFrame([paired_interval(paired,'functional_repaired','functional_original',field,.95) for field in probe_fields if field.startswith('clamp_')]).to_csv(dest/'healthy_feedback_probe_metric_intervals.csv',index=False)
    source_rows=json.loads((out/'formal/reference_collection.json').read_text())
    dagger=json.loads((out/'formal/dagger_collection.json').read_text())
    summary=dict(methods=methods,seeds=seeds,supervised_reference_episodes=len(source_rows),
        dagger_episodes=len(dagger),training_teacher_queries=sum(r['teacher_queries'] for r in source_rows+dagger),
        candidate_episodes=int(budget.candidate_episodes.sum()),development_episodes=int(budget.development_episodes.sum()),
        training_physical_steps=int(budget.physical_steps.sum())+sum(r['physical_steps'] for r in source_rows+dagger),
        episode_wall_seconds_sum=float(budget.episode_wall_seconds.sum()),
        confirmation_episodes=completion['episodes'],final_episodes=len(final),independent_base_worlds=10,
        diagnostic_confirmation_teacher_queries=int(frame.teacher_queries.sum()),
        final_falls=int(final.fall.sum()),primary=primary,
        tail_improvement_by_method=budget.groupby('method').tail_relative_best_improvement.mean().to_dict())
    cumulative_updates=int(budget.actual_supervised_updates.sum())
    inherited_updates=1200*len(seeds) if 'functional_compute_matched' in methods else 0
    summary['cumulative_updates_per_model_lineage_sum']=cumulative_updates
    summary['unique_executed_seed_gradient_updates']=cumulative_updates-inherited_updates
    summary['batched_optimizer_step_calls']=(cumulative_updates-inherited_updates)//len(seeds)
    summary['supervised_learning_state_presentations']=(cumulative_updates-inherited_updates)*32*30
    summary['formal_training_wall_seconds']=json.loads((out/'formal_training_complete.json').read_text())['elapsed_wall_seconds']
    summary['confirmation_wall_seconds']=completion['elapsed_wall_seconds']
    summary['supervised_group_wall_seconds']=sum(r['seconds'] for r in json.loads((out/'formal/supervised_timings.json').read_text()))
    summary['compute_matching']=json.loads((out/'formal/compute_matched_supervision.json').read_text())
    summary['closed_loop_weight_updates']=int(budget['rounds'].sum())
    summary['development_and_excluded_budget']=development_accounting(out)
    summary['reused_prefix_supervised_group_seconds']=sum(r['seconds'] for r in json.loads((out/'formal/supervised_timings.json').read_text()) if r['stage']==400)
    summary['independent_seed_training_data']=json.loads((out/'formal/supervised_complete.json').read_text())['episodes_available_per_seed']
    background_frame=pd.read_csv(out/'formal/confirmation/background.csv')
    background_summary=background_frame.groupby('method')[METRICS].mean().reset_index()
    background_summary.to_csv(dest/'background_summary.csv',index=False)
    save(dest/'result.json',summary)
    aggregate=final.groupby('method')[METRICS].mean().reindex(methods).reset_index()
    conditional=final.groupby(['condition','method'])[['task_cost','early_heading_iae','late_heading_iae','speed_mae','mean_P','fall']].mean().reset_index()
    by_seed=final.groupby(['method','seed'])[['task_cost','early_heading_iae','late_heading_iae','speed_mae','fall']].mean().reset_index()
    worst=by_seed.loc[by_seed.groupby('method').task_cost.idxmax()]
    worst.to_csv(dest/'worst_seed_by_method.csv',index=False)
    timing=pd.DataFrame(json.loads((out/'formal/supervised_timings.json').read_text())).groupby('method').seconds.sum().to_dict()
    timing['functional_compute_matched']=summary['compute_matching']['old_initial_seconds']+summary['compute_matching']['topup_seconds']
    supervised_table=budget.groupby('method')[['actual_supervised_updates','parameter_count']].first().reset_index()
    supervised_table['supervised_wall_seconds_five_seed_batch']=supervised_table.method.map(timing)
    supervised_table.to_csv(dest/'supervision_compute.csv',index=False)
    report=f'''# E0实际训练与独立确认结果

本报告从已保存结果生成；完整配置、轨迹、优化器和失败均在[本轮目录](../../../../research/dna_steering/results/{out.name})。原语、观测、坐标核心、Go2和共同低层未改。原配方指共同新任务/身体目标下的原单步监督方式，不是完整历史流水线复刻。

## 实际执行

- 正式方法：{len(methods)}；独立训练种子：{seeds}。
- 共同参考示范{len(source_rows)}回合，学生采样{len(dagger)}回合；训练教师查询{summary['training_teacher_queries']}次。
- 每个种子仅使用40条共同参考与24条本种子学生轨迹；学生数据只在同一种子的各方法之间共享，种子间不交换适应性数据。被排除的共享池尝试另列为开发记录。
- 正式候选物理回合{summary['candidate_episodes']}，开发回合{summary['development_episodes']}，实际训练物理步{summary['training_physical_steps']}（包含共同示范/学生采样）。
- 独立确认{completion['episodes']}回合，其中最终预算{len(final)}；10个基础世界，镜像/相位/条件属于配对，不是额外独立样本。
- 确认阶段另有{summary['diagnostic_confirmation_teacher_queries']}次教师查询，仅供活动诊断，未进入策略、训练或模型选择；与训练教师预算分开计数。
- 最终跌倒{summary['final_falls']}次。阶段墙钟与逐拟合物理运行时间见JSON/CSV；并行进程时间之和不等于实际等待时长。
- 正式重启训练流程记录墙钟{summary['formal_training_wall_seconds']/60:.2f}分钟，另列复用监督前缀耗时；独立确认墙钟{summary['confirmation_wall_seconds']/60:.2f}分钟。最终预算取{completion['budgets'][-1]}轮以内按开发代价选择的权重，不一定是最后一步。

## 最终预算的全部主要均值

{table(aggregate,['method','task_cost','early_heading_iae','late_heading_iae','early_speed_iae','late_speed_iae','mechanical_work','mean_P','fall','joint_pass'])}

IAE单位分别为rad·s与m；机械功为J。原始未观察时段不伪造为实测误差，任务代价另外包含显式缺失惩罚。P仅为诊断，未进入奖励。

joint_pass是本轮预先设定的方向/速度工程阈值联合通过率，不是关节范围检查；这些阈值未被证明在整个S/P动作域均可达，不能仅凭未通过推断网络结构不足。

{table(aggregate,['method','heading_mae','speed_mae','response_delay','response_censored','height_min','roll_pitch_max','activity_change','mean_S'])}

响应延迟使用实际采样时间，未达到阈值的1.5秒记为截尾并单独报告；积分误差按20ms控制区间右端的实际身体误差积分。

{table(aggregate,['method','directed_yaw_05','directed_yaw_15','change_early_heading_iae','change_late_heading_iae','change_early_speed_iae','change_late_speed_iae'])}

实际偏航位移按目标切换方向投影；停止转向事件则按减小事件前角速度的方向投影。动力学变化窗口仅为诊断，不进入训练代价；名义条件无变化事件，该列均值仅来自其余条件。

## 预先规定的主比较

收益为参考减候选的共同任务代价；正值有利于候选。三个主比较采用98.33%种子/基础世界配对区间；其他指标的95%区间为探索性。

{table(pd.DataFrame(primary),['reference','candidate','benefit','low','high','confidence'])}

## 条件分解

{table(conditional)}

## 每个训练种子

{table(by_seed)}

按共同任务代价确定的最差种子：

{table(worst)}

## 固定人工参考与历史模型背景

{table(background_summary,['method','task_cost','early_heading_iae','late_heading_iae','speed_mae','mechanical_work','mean_P','fall'])}

人工参考仅整定原高层的5个增益，使用相同当前状态和S/P动作域。它未参与神经模型选型或改变共同教师。历史功能模型为801–803，与本轮1301–1305不同，不作为同种子因果对照。

## 健康腿反馈诊断

{table(probe_summary,['method','condition','clamp_cost_increase','task_cost_clamped','task_cost_closed'])}

{table(probe_summary,['method','condition','clamp_change_early_heading_iae_increase','clamp_change_late_heading_iae_increase','clamp_change_early_speed_iae_increase','clamp_change_late_speed_iae_increase','clamp_mechanical_work_increase','clamp_fall_increase'])}

附加640次固定诊断：牵引下降期间令三条健康腿重放对应名义轨迹，受影响腿仍闭环。clamp_cost_increase为重放减正常闭环，正值说明健康腿反馈有益。只比较两种功能递归配方；排除目标依赖实际航向的停止转向族，以保证外部目标相同。该干预采用名义世界活动磁带，是特权诊断，不是部署基线，未用于训练或选模。两配方干预收益差的探索性配对95%区间见healthy_feedback_probe_interval.json；不能据此断言最优跨腿分配或某个S/P通道的因果效能。

上表同时给出真实方向/速度积分误差与机械工作差，检查代价变化是否只来自活动平滑项。身体分项属于探索性诊断，不是新增主比较；不能只凭综合代价差宣称运动分配有效。

## 预算、曲线与失败

逐拟合更新、实际物理步、时间与末段改善见[预算表](../../../../research/dna_steering/results/{out.name}/analysis/training_budget_by_fit.csv)。旧监督计算匹配组的真实额外更新见compute_matched_supervision.json；不能只按文件标签1200解释其实际更新数。

正式唯一执行的种子梯度更新共{summary['unique_executed_seed_gradient_updates']}，按5种子批处理实际调用Adam共{summary['batched_optimizer_step_calls']}次，学习段状态呈现共{summary['supervised_learning_state_presentations']}。时间匹配组复用原组的1200步前缀，只对之后的额外更新计费，避免把复用计算重复相加；序列预热不计入学习段状态数，但已包含在墙钟。

真实物理搜索权重更新共{summary['closed_loop_weight_updates']}次。每拟合的监督更新、参数量与5种子批处理的监督优化墙钟如下；墙钟包含Python/Torch与同步，不能当作纯GPU内核时间。

{table(supervised_table)}

开发、人工参考整定和被排除尝试另列analysis/development_and_excluded_budget.json。被中断尝试在首次16轮写盘前执行的部分候选回合数无法恢复，明确记为未知，不虚构全项目精确总交互数；正式完成各拟合的回合和物理步完整记录。正式重启墙钟不含复用前400步的监督耗时{summary['reused_prefix_supervised_group_seconds']:.1f}秒，该时间单列，不能把重启时间冒充全流程耗时。

![学习曲线](../../../../research/dna_steering/results/{out.name}/analysis/learning_curves.png)

![实际转向响应学习曲线](../../../../research/dna_steering/results/{out.name}/analysis/response_learning.png)

响应曲线仅含名义条件中的开始转向、反向和同步切换三族，排除速度单任务与停止转向，以免把停止时的零响应需求与主动转向混为一谈。该图是冻结结果的探索性解释，未用于选模。

![按相位的招募](../../../../research/dna_steering/results/{out.name}/analysis/phase_recruitment.png)

![预选案例](../../../../research/dna_steering/results/{out.name}/analysis/fixed_case.png)

![实际路径](../../../../research/dna_steering/results/{out.name}/analysis/fixed_case_path.png)

失败/阈值未通过均保留在analysis/failures_and_threshold_misses.csv，完整条件、逐种子和任务族表见analysis。相位图为描述性，不能把时间采样点当独立样本或据活动相关关系断言因果补偿。

正式确认后未再修改权重、配方或选择规则。科学判断与A/B决策另见e0_interpretation.md及e0_handoff.md。
'''
    (Path(__file__).resolve().parents[3]/'docs/archive/stages/e0/e0_results.md').write_text(report,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
