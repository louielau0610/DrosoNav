"""Report actual A data, bounded draws, fresh worlds and identical snapshot starts."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import scipy
from research.flynav_v03.features import ROOT
from research.flynav_v03.formal import save_rows
from research.flynav_v03.experiment import save_json
from research.flynav_v03.recovery_data import TYPES
from research.flynav_v03.dagger_report import read_rows,number,average,scene_values,interval,paired,table


def percent(value):
    return '—' if not np.isfinite(value) else f'{100*value:.1f}%'


def label(name):
    return name.replace('BioTrainable','Bio').replace('UnstructuredSmall','Small').replace('BioScrambled','Scrambled').replace('_',' ')


def summary_row(rows,strategy,mode,subset='all'):
    sub=[r for r in rows if r['strategy']==strategy]
    row=dict(mode=mode,subset=subset,strategy=strategy,episodes=len(sub),worlds=len({r['scene'] for r in sub}))
    for k in ['success','collision','timeout','stationary_s','mean_speed','path_m','goal_progress',
              'goal_region_path_efficiency_lower_bound','progress_first_2s','recovered_direction',
              'first_effective_recovery_s','recurrence_after_recovery']:
        row[k]=average(sub,k)
    row['direction_recovered_episodes']=int(sum(number(r,'recovered_direction') for r in sub))
    row['direction_recovery_time_observed']=sum(np.isfinite(number(r,'first_effective_recovery_s')) for r in sub)
    row['recurrence_given_recovered']=sum(number(r,'recurrence_after_recovery') for r in sub)/max(1,row['direction_recovered_episodes'])
    row['recovery_action_agreement']=sum(number(r,'offline_recovery_correct') for r in sub)/max(1,sum(number(r,'offline_recovery_labels') for r in sub))
    if sub:
        for k in ['success','collision','timeout']:
            _,lo,hi=interval(list(scene_values(sub,k).values()));row[k+'_ci_low']=lo;row[k+'_ci_high']=hi
    else:
        for k in ['success','collision','timeout']:row[k+'_ci_low']=np.nan;row[k+'_ci_high']=np.nan
    return row


def comparisons(rows,names,mode):
    choices=[(f'{b}_Recovery',f'{b}_Standard') for b in names]+[
        ('BioTrainable_Recovery','UnstructuredSmall_Recovery'),('BioTrainable_Recovery','BioScrambled_Recovery')]
    result=[]
    for a,b in choices:
        for k in ['success','collision','timeout']:
            row=paired(rows,a,b,k);row['mode']=mode;result.append(row)
    return result


def training_artifacts(out,cfg):
    validations=[];fits=[]
    for seed in cfg['training_seeds']:
        validations+=read_rows(out/f'validation_{seed}.csv');fits+=read_rows(out/f'train_curves_{seed}.csv')
    save_rows(out/'validation_metrics.csv',validations);save_rows(out/'train_curves.csv',fits)
    curves=[];fig,axes=plt.subplots(3,2,figsize=(12,10))
    strategies=[f'{b}_{m}' for b in cfg['models'] for m in cfg['methods']]
    for i,seed in enumerate(cfg['training_seeds']):
        for strategy in strategies:
            ys={k:[] for k in ['success','collision']}
            for phase in range(5):
                sub=[r for r in validations if int(r['seed'])==seed and r['strategy']==strategy and int(r['phase'])==phase]
                row=dict(strategy=strategy,seed=seed,updates=phase*cfg['checkpoint_every'],
                    success=average(sub,'success'),collision=average(sub,'collision'),timeout=average(sub,'timeout'))
                curves.append(row)
                for k in ys:ys[k].append(row[k])
            for j,k in enumerate(ys):
                axes[i,j].plot(np.arange(5)*cfg['checkpoint_every'],ys[k],'-o',ms=3,label=label(strategy))
                axes[i,j].set(title=f'Seed {seed}: validation {k}',xlabel='Optimizer updates',ylim=(-.02,1.02));axes[i,j].grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'figures/training_by_seed.png',dpi=160);plt.close(fig)
    save_rows(out/'validation_curves.csv',curves)
    return validations,fits


def sampling_artifacts(out,cfg):
    type_rows=[];episode_rows=[];segment_rows=[];summaries=read_rows(out/'sampling_summary.csv');coverage=read_rows(out/'coverage.csv')
    for seed in cfg['training_seeds']:
        with (out/f'data/state_index_{seed}.csv').open(encoding='utf-8-sig') as f:index={int(r['state_id']):r for r in csv.DictReader(f)}
        for method in cfg['methods']:
            with np.load(out/f'plans/{seed}_{method}.npz') as data:ids=data['state_id'].ravel()
            counts=Counter(index[int(i)]['recovery_type'] for i in ids)
            unique,draws=np.unique(ids,return_counts=True);episodes=defaultdict(lambda:dict(draws=0,frame_ids=0,recovery_draws=0));segments=defaultdict(lambda:dict(draws=0,frame_ids=0))
            for sid,n in zip(unique,draws):
                r=index[int(sid)];e=episodes[r['episode_id']];e['draws']+=int(n);e['frame_ids']+=1;e['recovery_draws']+=int(n)*(r['recovery_type']!='normal')
                e.update(scene=r['scene_group_id'],source=r['source_strategy'])
                seg=segments[r['segment_id']];seg['draws']+=int(n);seg['frame_ids']+=1;seg.update(episode_id=r['episode_id'],scene=r['scene_group_id'],recovery_type=r['recovery_type'])
            episode_rows.extend(dict(seed=seed,method=method,episode_id=e,**v) for e,v in episodes.items())
            segment_rows.extend(dict(seed=seed,method=method,segment_id=e,**v) for e,v in segments.items())
            for kind in TYPES:
                subset=[i for i in np.unique(ids) if index[int(i)]['recovery_type']==kind]
                type_rows.append(dict(seed=seed,method=method,recovery_type=kind,draws=counts[kind],fraction=counts[kind]/len(ids),
                    distinct_frame_ids=len(subset),episode_ids=len({index[int(i)]['episode_id'] for i in subset}),
                    worlds=len({index[int(i)]['scene_group_id'] for i in subset}),segments=len({index[int(i)]['segment_id'] for i in subset})))
    save_rows(out/'sampling_type_distribution.csv',type_rows)
    save_rows(out/'episode_repeats.csv',episode_rows);save_rows(out/'segment_repeats.csv',segment_rows)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for i,mode in enumerate(['pool','draws']):
        groups=cfg['training_seeds'] if mode=='pool' else cfg['methods'];bottom=np.zeros(len(groups))
        for kind in TYPES:
            if mode=='pool':
                y=[sum(int(r['states']) for r in coverage if int(r['seed'])==s and r['recovery_type']==kind)/sum(int(r['states']) for r in coverage if int(r['seed'])==s) for s in groups]
            else:y=[np.mean([r['fraction'] for r in type_rows if r['method']==m and r['recovery_type']==kind]) for m in groups]
            axes[i].bar(np.arange(len(groups)),y,bottom=bottom,label=kind);bottom+=y
        axes[i].set_xticks(np.arange(len(groups)),groups);axes[i].set(title='Raw frozen pool' if mode=='pool' else 'Actual sampler draws',ylim=(0,1),ylabel='Fraction')
    axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'figures/sampling_types.png',dpi=160);plt.close(fig)
    return summaries,coverage,type_rows


def examples(out,rows,world):
    records=[]
    order=sorted([r for r in rows if r['condition']=='clean' and r['strategy']!='Oracle'],
        key=lambda r:(r['strategy']!='BioTrainable_Recovery',r['strategy']!='UnstructuredSmall_Recovery',r['strategy'],int(r['seed']),int(r['scene'])))
    for outcome in ['success','collision','timeout']:
        selected=None
        for row in order:
            if number(row,outcome)!=1:continue
            path=out/'trajectories'/f"closed_loop_{row['strategy']}_{row['seed']}_clean_{row['scene']}.json"
            data=json.loads(path.read_text());scene=data['scene'];trace=data['trajectory']
            direct_gap=None;deviation=None
            if outcome=='success':
                if np.any(np.array(scene['velocity'])) or not number(row,'near_turn_before_goal'):continue
                goal=np.array(scene['goal']);objects=np.array(scene['positions']);u=np.clip(objects@goal/(goal@goal),0,1)
                direct_gap=float(np.min(np.linalg.norm(objects-u[:,None]*goal,axis=1)-np.array(scene['radii'])-world['robot_radius']))
                xy=np.array([r['before']['position'] for r in trace]);deviation=float(np.max(np.abs(xy[:,0]*goal[1]-xy[:,1]*goal[0])/np.linalg.norm(goal)))
                if direct_gap>0 or deviation<.15:continue
            selected=(row,scene,trace,path,direct_gap,deviation);break
        if selected is None:continue
        row,scene,trace,path,direct_gap,deviation=selected
        records.append(dict(outcome=outcome,strategy=row['strategy'],seed=int(row['seed']),scene=int(row['scene']),
            trace=path.relative_to(out).as_posix(),duration_s=number(row,'duration_s'),path_m=number(row,'path_m'),
            terminal_goal_distance=number(row,'terminal_goal_distance'),minimum_observed_gap=min(r['gap_m'] for r in trace),
            last_queued_action=trace[-1]['queued_action'],last_executed_action=trace[-1]['executed_action'],
            direct_static_goal_line_gap=direct_gap,max_goal_line_deviation=deviation))
    save_json(out/'trajectory_examples.json',records)
    if records:
        fig,axes=plt.subplots(2,len(records),figsize=(5*len(records),8),squeeze=False)
        for j,e in enumerate(records):
            data=json.loads((out/e['trace']).read_text());scene=data['scene'];trace=data['trajectory'];ax=axes[0,j]
            xy=np.array([r['before']['position'] for r in trace]+[trace[-1]['after']['position']]);ax.plot(xy[:,0],xy[:,1],lw=2);ax.plot(*xy[0],'ko');ax.plot(*scene['goal'],'g*',ms=12)
            for p,v,r in zip(scene['positions'],scene['velocity'],scene['radii']):
                ax.add_patch(plt.Circle(p,r+world['robot_radius'],color='r',alpha=.15));ax.add_patch(plt.Circle(p,r,color='r',alpha=.3))
                if np.linalg.norm(v):ax.arrow(*p,*(np.array(v)*e['duration_s']),width=.012,color='r',length_includes_head=True)
            ax.set(title=f"{label(e['strategy'])}: {e['outcome']}\n{e['seed']}/{e['scene']}",xlabel='x (m)',ylabel='y (m)');ax.axis('equal');ax.grid(alpha=.2)
            ax=axes[1,j];t=[r['observation_time'] for r in trace]
            for k,l in [('measured_v','v (m/s)'),('measured_w','w (rad/s)'),('gap_m','surface gap (m)')]:ax.plot(t,[r[k] for r in trace],label=l)
            ax.set(xlabel='Time (s)');ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'figures/trajectory_examples.png',dpi=160);plt.close(fig)
    return records


def fmt(r,k):return '—' if not np.isfinite(r[k]) else f'{r[k]:.3f}'


def generate(out):
    assert (out/'evaluation_complete.json').is_file();cfg=json.loads((out/'config.json').read_text());world=json.loads((out/'world.json').read_text())
    rows=read_rows(out/'episode_metrics.csv');bank=json.loads((out/'snapshot_bank.json').read_text())
    strategies=[f'{b}_{m}' for b in cfg['models'] for m in cfg['methods']]+['Oracle']
    expected=(len(strategies[:-1])*len(cfg['training_seeds'])+1)*(cfg['test_groups']+len(world['ood'])*cfg['ood_groups']+len(bank['snapshots']))
    assert len(rows)==expected
    assert all(number(r,'success')+number(r,'collision')+number(r,'timeout')==1 for r in rows)
    assert all(number(r,'teacher_queries')==number(r,'teacher_takeovers')==0 for r in rows if r['strategy']!='Oracle')
    clean=[r for r in rows if r['mode']=='closed_loop' and r['condition']=='clean'];snap=[r for r in rows if r['mode']=='snapshot']
    main=[summary_row(clean,s,'closed_loop') for s in strategies];save_rows(out/'summary.csv',main)
    main_pairs=comparisons(clean,cfg['models'],'closed_loop');save_rows(out/'paired_comparisons.csv',main_pairs)
    teacher={int(r['scene']):r for r in snap if r['strategy']=='Oracle'}
    for r in snap:
        r['teacher_restored']=int(teacher[int(r['scene'])]['success'])
        r['initial_action_matches_teacher']=int(r['first_action']==teacher[int(r['scene'])]['first_action'])
    save_rows(out/'snapshot_metrics.csv',snap)
    snap_summary=[];snap_pairs=[]
    subsets=[('all',snap),('teacher_restored',[r for r in snap if r['teacher_restored']]),('teacher_not_restored',[r for r in snap if not r['teacher_restored']])]
    subsets += [(k,[r for r in snap if r['snapshot_type']==k]) for k in TYPES[1:]]
    for name,sub in subsets:
        for s in strategies:
            entry=summary_row(sub,s,'snapshot',name)
            entry['initial_action_agreement']=average([r for r in sub if r['strategy']==s],'initial_action_matches_teacher');snap_summary.append(entry)
        if sub:
            for p in comparisons(sub,cfg['models'],'snapshot'):p['subset']=name;snap_pairs.append(p)
    save_rows(out/'snapshot_summary.csv',snap_summary);save_rows(out/'snapshot_paired_comparisons.csv',snap_pairs)
    source_rows=[]
    for source in sorted({r['snapshot_source'] for r in snap}):
        for s in strategies:source_rows.append(summary_row([r for r in snap if r['snapshot_source']==source],s,'snapshot',source))
    save_rows(out/'snapshot_source_summary.csv',source_rows)
    ood=[];ood_pairs=[];ids={str(cfg['test_base_seed']+i) for i in range(cfg['ood_groups'])}
    for cond in ['clean']+world['ood']:
        sub=[r for r in rows if r['mode']=='closed_loop' and r['condition']==cond and r['scene'] in ids]
        for s in strategies:
            row=summary_row(sub,s,'closed_loop',cond);row['condition']=cond;ood.append(row)
        for b in cfg['models']:
            for k in ['success','collision','timeout']:ood_pairs.append(paired(sub,f'{b}_Recovery',f'{b}_Standard',k,cond))
    save_rows(out/'ood_summary.csv',ood);save_rows(out/'ood_paired_comparisons.csv',ood_pairs)
    interactions=[]
    for other in ['UnstructuredSmall','BioScrambled']:
        for metric in ['success','collision']:
            values={s:scene_values([r for r in clean if r['strategy']==s],metric) for s in ['BioTrainable_Recovery','BioTrainable_Standard',other+'_Recovery',other+'_Standard']}
            delta=[values['BioTrainable_Recovery'][g]-values['BioTrainable_Standard'][g]-values[other+'_Recovery'][g]+values[other+'_Standard'][g] for g in sorted(values['BioTrainable_Recovery'])]
            point,lo,hi=interval(delta);interactions.append(dict(comparison='Bio sampler effect minus '+other+' sampler effect',metric=metric,difference=point,ci_low=lo,ci_high=hi,worlds=len(delta)))
    save_rows(out/'sampler_structure_interactions.csv',interactions)
    validations,fits=training_artifacts(out,cfg);sampling,coverage,types=sampling_artifacts(out,cfg)
    assert all(int(r['maximum_recovery_full_pool_epoch_repeat'])<=4 and int(r['maximum_recovery_total_repeat'])<=8 for r in sampling if r['method']=='Recovery')
    examples_data=examples(out,clean,world)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,summary,title in [(axes[0],main,'Fresh full episodes'),(axes[1],[r for r in snap_summary if r['subset']=='all'],'Identical recovery starts')]:
        bottom=np.zeros(len(strategies))
        for k,c in zip(['success','collision','timeout'],['#40976e','#c95454','#c3b369']):
            y=np.array([r[k] for r in summary]);ax.bar(np.arange(len(strategies)),y,bottom=bottom,label=k,color=c);bottom+=y
        ax.set(title=title,ylim=(0,1));ax.set_xticks(np.arange(len(strategies)),[label(s) for s in strategies],rotation=45,ha='right')
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'figures/endpoints.png',dpi=160);plt.close(fig)
    primary=lambda k:next(r for r in main_pairs if r['left']=='BioTrainable_Recovery' and r['right']=='BioTrainable_Standard' and r['metric']==k)
    ds=primary('success');dc=primary('collision');passed=ds['difference']>=cfg['practical_success_gain'] and dc['ci_high']<=cfg['collision_ci_upper_limit']
    precision=('成功差区间仍包含+10个百分点，当前结果不能排除该实用收益。' if ds['ci_low']<=.1<=ds['ci_high'] else ('成功差区间上界低于+10个百分点，本批可排除这一量级的收益（描述性区间）。' if ds['ci_high']<.1 else '成功差区间下界已高于+10个百分点。'))
    collision_precision=('碰撞差区间仍容许超过+5个百分点的恶化，未满足安全区间门槛。' if dc['ci_high']>.05 else '碰撞差区间上界在+5个百分点以内。')
    decision=dict(primary_success_difference=ds,primary_collision_difference=dc,practical_target_met=bool(passed),
        criterion='point success difference >= .10 and collision difference 95% CI upper <= .05',
        go_no_go='GO for an independent control confirmation; no deployment authorization.' if passed else 'NO-GO for adopting this sampler as an established improvement.',precision=precision,collision_precision=collision_precision)
    save_json(out/'decision.json',decision)
    by={r['strategy']:r for r in main};snby={r['strategy']:r for r in snap_summary if r['subset']=='all'}
    latency=read_rows(out/'latency.csv');probes=read_rows(out/'training_teacher_probes.csv');selected=[]
    for seed in cfg['training_seeds']:
        selected.extend(dict(strategy=n,seed=seed,selected_phase=p,selected_updates=p*cfg['checkpoint_every']) for n,p in json.loads((out/f'selected_{seed}.json').read_text()).items())
    save_rows(out/'selected_checkpoints.csv',selected)
    def ptext(p):return f"{100*p['difference']:+.1f} [{100*p['ci_low']:+.1f}, {100*p['ci_high']:+.1f}]"
    endpoint_table=lambda data:table(['策略','到达','碰撞','超时','停车秒','方向恢复'],[[label(r['strategy']),percent(r['success']),percent(r['collision']),percent(r['timeout']),fmt(r,'stationary_s'),percent(r['recovered_direction'])] for r in data])
    title='# FlyNav v0.3 Recovery-Aware Replay A：正式报告'
    text=[title,'','**结论：'+decision['go_no_go']+'**',
        '',f"主比较Bio Recovery−Bio Standard：到达差{ptext(ds)}个百分点；碰撞差{ptext(dc)}个百分点。{precision}{collision_precision}",
        '', '## 1. 实际执行与唯一变量','',
        '本批已完成同期重训、120新世界无接管闭环、独立冻结恢复快照及五类OOD。Standard和Recovery均使用相同最终四轮DA池与原专家集、相同BC热启动及2048更新；不是沿用历史28.9%作对照。历史成绩来自逐轮在线DAgger/旧测试，不能与本批冻结池重训混用样本或作配对效应。',
        '', 'Bio、Small、Scrambled均做两臂×3种子，共18次完整训练/36864更新。batch64、每512更新重置AdamW、lr.001、wd.001；层、参数集合、视觉、输入、归一化、动作空间、延迟、物理任务、教师/奖励均未改。可训策略参数Bio/Scrambled=5139、Small=4998，包含未用模块的注册数量沿用原架构。选型使用24新验证世界及同一碰撞约束规则，含0轮候选；120主测试及快照评价在全部训练/选型完成后才开放。',
        '', '来源/阈值/字段详见[冻结协议](recovery_protocol.md)、[字段映射](field_mapping.md)、[执行记录](execution.md)。所有旧结果只读。本批训练新标签/新监督查询=0；原11905帧的物理历史按已存动作重建，所有context和终点核对一致，未存warmup命令的120次诊断调用单列。3个新DA池57054/58311/59438有效帧，合计174803，而非每种子174803。',
        '', '## 2. 标签、真实支持与重复','',
        table(['种子','类型','原始帧标识','episode','连续段','世界'],[[r['seed'],r['recovery_type'],r['states'],r['episodes'],r['segments'],r['worlds']] for r in coverage]),
        '', '标签优先级near→stalled→post-turn→normal。阈值和1秒完整过去均按协议冻结，元数据只用于抽样/评价；不输入学生。不同帧标识不等于独立物理状态，重复前缀/相邻帧及同世界episode仍相关；统计以世界为单位。',
        '',table(['种子','方法','实际恢复占比','不同恢复帧ID','总不同帧ID','恢复帧每完整池epoch最大重复','恢复帧全程最大重复','所有帧全程最大重复'],[
            [r['seed'],r['method'],percent(float(r['recovery_fraction'])),r['distinct_recovery_states'],r['distinct_states'],r['maximum_recovery_full_pool_epoch_repeat'],r['maximum_recovery_total_repeat'],r['maximum_total_repeat']] for r in sampling]),
        '', 'Standard忠实保留原源/启动配方；按本轮较宽标签，其恢复比例已经18.9–20.9%。Recovery的15%并非提高总恢复比例，而是三类等额目标、类型内episode均匀、帧/episode重复限制的组合采样干预；不能把结果解释为单纯“增加恢复总量”的因果检验。常规启动帧为保留原配方使用16更新多样性窗口，不受恢复完整池epoch上限冒名覆盖；其较高全程重复在表中照实呈现。',
        '', '每恢复帧每完整池曝光epoch≤4，epoch长度由有效池帧数/64向上取整；本批每帧全程≤8，batch同episode≤4。三类型容量不足时按预设顺序调配其他恢复类，最后才normal补位，实际类型和shortfall见plans/batch_statistics_*、sampling_type_distribution.csv。全部原始抽样顺序在plans/<seed>_<method>.npz，以state_id连接data/state_index_<seed>.csv，逐帧/段/episode重复均可复核。',
        '', '开发批_01在揭盲前发现短窗口允许少数恢复帧全程重复112次，停止保留；正式_02补充完整池epoch上限，从原相同BC重新训练，不使用开发权重。该修正只依据训练抽样重复统计。',
        '', '![标签/实际抽样分布](figures/sampling_types.png)',
        '', '## 3. 120新世界主结果','',endpoint_table(main),
        '', '各学生360条clean episode=120世界×3种子，Oracle120条且使用更多几何。到达/碰撞/超时互斥，停车/方向恢复不代替任务终点。辅助连续量按episode等权平均，不把撞死前短路程当高效率。路径效率列保存(goal距离−到达容差)的直线路径下界/实际后续路径，成功外为0；它不是标准SPL。',
        '',table(['配对左−右','指标','差及95%区间（百分点）'],[[label(r['left'])+' − '+label(r['right']),r['metric'],ptext(r)] for r in main_pairs]),
        '', '主比较为Bio两臂；其他及结构×采样交互为探索性，未做多重校正。先在每世界内平均3种子，再1000次世界bootstrap；不把训练/验证帧、episode、种子或快照扩成独立世界。区间条件于这3个训练种子，未充分估计总体种子方差。采样效应与结构交互见sampler_structure_interactions.csv。',
        '', '![联合终点](figures/endpoints.png)',
        '', '## 4. 同起点Recovery Snapshot Bank','',
        f"实际冻结{len(bank['snapshots'])}个快照，来自{bank['worlds']}个独立世界，类型{bank['counts']}。每世界最多1快照，全部策略从同物理状态、延迟队列、RNG、光流前帧/掩码、局部滤波及16步块内视觉历史继续，时限为原160步减已用步数。噪声、光流历史、队列恢复及与原执行路径一致性已作专门检查。",
        '', '快照优先来自固定历史Bio/Small访问，未出现目标类才用冻结的合法动作前缀，完整分来源结果在snapshot_source_summary.csv。类型分配固定随机均衡以避开seed%3动态世界规则；纳入不看教师结果。捕获在当前render之前，无未来帧、几何真值或恢复标签输入学生。',
        '',endpoint_table([r for r in snap_summary if r['subset']=='all']),
        '',table(['教师条件子集','策略','世界数','到达','碰撞','超时','前2秒进展m','方向恢复'],[
            [r['subset'],label(r['strategy']),r['worlds'],percent(r['success']),percent(r['collision']),percent(r['timeout']),fmt(r,'progress_first_2s'),percent(r['recovered_direction'])]
            for r in snap_summary if r['subset'] in ['teacher_restored','teacher_not_restored']]),
        '', '教师成功/未成功是固定规划器在相同剩余时限内的事后描述，不是绝对可解/不可解证明。全库主结果没有筛掉任何教师失败快照。前2秒进展在提前终止时用实际较短时长，仍须联合看碰撞；方向恢复要求经历恢复状态后，连续.5秒normal、目标偏角≤25°且实测前速>.25m/s。首次恢复时刻只在恢复者中可观测，未恢复为删失；再次陷入恢复的条件比例及类型/来源、同起点首动作专家一致性见snapshot_summary.csv。',
        '',table(['同起点配对','指标','差及95%区间（百分点）'],[[label(r['left'])+' − '+label(r['right']),r['metric'],ptext(r)] for r in snap_pairs if r['subset']=='all']),
        '', '## 5. 训练曲线、检查点与OOD','',
        '曲线是24验证世界各轮真实rollout，非测试曲线。0/512/1024/1536/2048更新全部保存；相同初始化两臂0轮验证确定性复用，最终测试没有轨迹复用。若所选0轮，明确表示本配方未通过验证选择，而非新训练有效。',
        '', '![三种子训练曲线](figures/training_by_seed.png)','',
        table(['策略','种子','所选更新'],[[label(r['strategy']),r['seed'],r['selected_updates']] for r in selected]),
        '',table(['策略','OOD/同源clean','到达','碰撞','超时'],[[label(r['strategy']),r['condition'],percent(r['success']),percent(r['collision']),percent(r['timeout'])] for r in ood]),
        '', 'OOD每条件仅12同源基础世界；clean行同样只取这12组。变体不增加独立样本数，OOD不参与选型；配对区间另存ood_paired_comparisons.csv。教师训练探针不筛数据，成功与失败全部保留：',
        '',table(['种子','类型','探针episode','世界','到达','碰撞','超时'],[
            [seed,k,len(sub),len({r['scene'] for r in sub}),sum(int(r['success']) for r in sub),sum(int(r['collision']) for r in sub),sum(int(r['timeout']) for r in sub)]
            for seed in cfg['training_seeds'] for k in TYPES[1:] for sub in [[r for r in probes if int(r['seed'])==seed and r['recovery_type']==k]]]),
        '', '## 6. 实际轨迹与端到端时延','',
        '![绕行成功/碰撞/停滞](figures/trajectory_examples.png)',
        '',table(['终点','策略/种子/世界','秒','路径m','末态距目标m','末拍入队/执行','原轨迹'],[
            [e['outcome'],f"{label(e['strategy'])}/{e['seed']}/{e['scene']}",f"{e['duration_s']:.1f}",f"{e['path_m']:.2f}",f"{e['terminal_goal_distance']:.2f}",
             f"{e['last_queued_action']}/{e['last_executed_action']}",f"[JSON]({e['trace']})"] for e in examples_data]),
        '', '成功例按固定策略/种子/世界顺序寻找：静态障碍、直达目标线会与膨胀障碍相交、实际路径偏离直线>.15m并在近障时转向且无碰撞到达。它是几何绕行行为证据，不是LC4感知机制的因果证据。若未观察到某类轨迹，表中明确缺席，不伪造。所有学生例无教师接管，队列一拍执行差异保留。',
        '',table(['策略','ready帧','端到端p50/p95 ms'],[[label(r['strategy']),r['ready_frames'],f"{float(r['p50_ms']):.2f}/{float(r['p95_ms']):.2f}"] for r in latency]),
        '', '时延在训练/并行评价后单进程、CPU线程1，seed41首2个主测试世界回放，从render到原视觉、context、块历史和单个动作网络命令；不含几何标签/教师/物理推进/写盘，不含真实相机与驱动。回放不增加结果样本量。不同访问轨迹导致帧数不同，不能据此把时延差归因于采样算法加速。',
        '', '## 7. 判断与交付','',
        f"预定义目标是否达到：{passed}。{precision}{collision_precision} B预设覆盖触发为{json.loads((out/'b_eligibility.json').read_text())['eligible']}，决定在A揭盲前保存；本批不以测试成绩临时启动B。",
        '', '恢复分层没有改变学生信息边界；新标签定义与原phase不同，Standard已有更高总恢复占比，故结论限于本批15%等类型/重复受限采样配方。教师自身不可恢复、标签需要不可见状态、时序记忆与优化仍需由数据区分，不能凭负结果就扩网络或输入几何。',
        '', '详细研究判断在interpretation.md；复现见execution.md。原始逐世界episode_metrics.csv、snapshot_metrics.csv、抽样计划/重复、索引/连续段、每轮PT状态、配置/源码及图均已保存。历史DAgger28.9%只作背景，不冒充本批Standard。当前不进入ROS2/Gazebo、实机、多巴胺、GRU或静态主线。']
    (out/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    save_json(out/'environment.json',dict(python=platform.python_version(),platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,device='cpu',threads=1))
    save_json(out/'report_complete.json',dict(main_worlds=cfg['test_groups'],snapshot_worlds=bank['worlds'],practical_target_met=bool(passed)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();generate(ROOT/a.out)
