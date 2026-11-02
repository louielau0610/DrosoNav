"""Read actual DAgger artifacts; scene-paired statistics, figures and Chinese report."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import platform
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import scipy
from research.flynav_v03.features import ROOT
from research.flynav_v03.formal import save_rows
from research.flynav_v03.experiment import save_json
from research.flynav_v03.dagger_evaluate import load_policy

SHORT={'BioTrainable_DAgger':'Bio DAgger','BioScrambled_DAgger':'Scrambled DAgger',
       'UnstructuredSmall_DAgger':'Small DAgger','MOMENT_DAgger':'MOMENT DAgger',
       'BioTrainable_BC_extra':'Bio BC-extra','Parent_BioTrainable':'Parent Bio','Oracle':'Oracle'}
OUTCOMES=['success','collision','timeout']


def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def number(row,key):
    value=row.get(key,'')
    return np.nan if value in ('',None,'None') else float(value)


def average(rows,key):
    a=np.array([number(r,key) for r in rows]);a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan


def scene_values(rows,key):
    by=defaultdict(list)
    for r in rows:by[int(r['scene'])].append(number(r,key))
    return {s:float(np.mean(v)) for s,v in by.items()}


def interval(a):
    a=np.asarray(a,float);rng=np.random.default_rng(703029)
    sampled=a[rng.integers(len(a),size=(1000,len(a)))].mean(1)
    return float(a.mean()),*np.quantile(sampled,[.025,.975]).tolist()


def paired(rows,left,right,metric,condition='clean'):
    a=scene_values([r for r in rows if r['strategy']==left and r['condition']==condition],metric)
    b=scene_values([r for r in rows if r['strategy']==right and r['condition']==condition],metric)
    scenes=sorted(a.keys()&b.keys());point,lo,hi=interval([a[s]-b[s] for s in scenes])
    return dict(left=left,right=right,condition=condition,metric=metric,independent_groups=len(scenes),
                difference=point,ci_low=lo,ci_high=hi)


def percent(value):return f'{100*value:.1f}%'


def difference_text(r):
    return f"{100*r['difference']:+.1f} 个百分点（场景配对95%区间 {100*r['ci_low']:+.1f} 至 {100*r['ci_high']:+.1f}）"


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])


def learning_curves(out,training,budgets):
    rows=[]
    for seed in sorted({int(r['seed']) for r in training}):
        bs=sorted([r for r in budgets if int(r['seed'])==seed],key=lambda r:int(r['round']))
        for name in sorted({r['strategy'] for r in training}):
            for rnd in range(5):
                sub=[r for r in training if r['stage']=='validation' and r['strategy']==name and int(r['seed'])==seed and int(r['round'])==rnd]
                if not sub:continue
                used=[b for b in bs if int(b['round'])<=rnd]
                field='bc_extra_environment_steps' if name.endswith('BC_extra') else 'student_environment_steps'
                rows.append(dict(strategy=name,seed=seed,round=rnd,additional_labels=sum(number(b,'student_shared_queries') for b in used),
                    environment_steps=sum(number(b,field) for b in used),optimizer_updates=sum(number(b,'updates_per_model') for b in used),
                    success=average(sub,'success'),collision=average(sub,'collision'),timeout=average(sub,'timeout')))
    save_rows(out/'validation_curves.csv',rows)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for name in sorted({r['strategy'] for r in rows}):
        values=[]
        for rnd in range(5):
            sub=[r for r in rows if r['strategy']==name and r['round']==rnd]
            values.append({k:np.mean([r[k] for r in sub]) for k in ['additional_labels','environment_steps','success','collision']})
        for j,x in enumerate(['additional_labels','environment_steps']):
            for i,y in enumerate(['success','collision']):
                axes[i,j].plot([v[x] for v in values],[v[y] for v in values],'-o',label=SHORT[name],ms=4)
                axes[i,j].set(xlabel=x,ylabel='Validation '+y,ylim=(-.02,1.02));axes[i,j].grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'figures/learning_curves.png',dpi=160);plt.close(fig)
    seeds=sorted({r['seed'] for r in rows});fig,axes=plt.subplots(len(seeds),2,figsize=(12,10),squeeze=False)
    for i,seed in enumerate(seeds):
        for name in sorted({r['strategy'] for r in rows}):
            sub=sorted([r for r in rows if r['seed']==seed and r['strategy']==name],key=lambda r:r['round'])
            for j,key in enumerate(['success','collision']):
                axes[i,j].plot([r['additional_labels'] for r in sub],[r[key] for r in sub],'-o',ms=3,label=SHORT[name])
                axes[i,j].set(title=f'Seed {seed}: validation {key}',xlabel='Additional labels',ylim=(-.02,1.02));axes[i,j].grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'figures/learning_curves_by_seed.png',dpi=160);plt.close(fig)
    return rows


def trajectory_examples(out,rows,world):
    candidates=[r for r in rows if r['strategy']=='BioTrainable_DAgger' and r['condition']=='clean']
    selected=[]
    for outcome in OUTCOMES:
        sub=sorted([r for r in candidates if number(r,outcome)==1],key=lambda r:(int(r['seed']),int(r['scene'])))
        if sub:selected.append((outcome,sub[0]))
    fig,axes=plt.subplots(2,len(selected),figsize=(5*len(selected),8),squeeze=False);evidence=[]
    for col,(outcome,row) in enumerate(selected):
        source=row['trace_strategy'];path=out/'final/trajectories'/f"{source}_{row['seed']}_clean_{row['scene']}.json"
        saved=json.loads(path.read_text());trace=saved['trajectory'];scene=saved['scene']
        positions=np.array([t['before']['position'] for t in trace]+[trace[-1]['after']['position']])
        ax=axes[0,col];ax.plot(positions[:,0],positions[:,1],'-',lw=2);ax.plot(*positions[0],'ko');ax.plot(*scene['goal'],'g*',ms=13)
        duration=float(trace[-1]['after']['time'])
        for p,v,radius in zip(scene['positions'],scene['velocity'],scene['radii']):
            ax.add_patch(plt.Circle(p,radius+world['robot_radius'],color='r',alpha=.15))
            ax.add_patch(plt.Circle(p,radius,color='r',alpha=.3))
            if np.linalg.norm(v)>0:ax.arrow(*p,*(np.array(v)*duration),width=.015,color='r',length_includes_head=True)
        ax.set(title=f"Bio {outcome}; seed {row['seed']}, scene {row['scene']}",xlabel='x (m)',ylabel='y (m)');ax.axis('equal');ax.grid(alpha=.2)
        ax=axes[1,col];t=[r['observation_time'] for r in trace]
        ax.plot(t,[r['requested_v'] for r in trace],label='queued v',alpha=.8)
        ax.plot(t,[r['measured_v'] for r in trace],label='measured v')
        ax.plot(t,[r['gap_m'] for r in trace],label='surface gap')
        ax.set(xlabel='Time (s)',ylabel='m/s or m');ax.legend(fontsize=8);ax.grid(alpha=.2)
        moving=next((r['after']['time'] for r in trace if abs(r['measured_v'])>=.05),None)
        evidence.append(dict(outcome=outcome,seed=int(row['seed']),scene=int(row['scene']),round=int(row['round']),
            trace=path.relative_to(out).as_posix(),moving_time_s=moving,duration_s=duration,path_m=number(row,'path_m'),
            terminal_goal_distance=number(row,'terminal_goal_distance'),last_observed_gap_m=trace[-1]['gap_m'],
            last_student_action=trace[-1]['student_action'],last_executed_action=trace[-1]['executed_action'],
            teacher_queries=number(row,'teacher_queries'),teacher_takeovers=number(row,'teacher_takeovers')))
    fig.tight_layout();fig.savefig(out/'figures/trajectory_examples.png',dpi=160);plt.close(fig)
    save_json(out/'trajectory_examples.json',evidence);return evidence


def query_distributions(out,cfg):
    counts=Counter();totals=Counter()
    for seed in cfg['training_seeds']:
        with (out/f'teacher_queries_{seed}.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                group=(r['strategy'],r['seed'],r['round'],r['phase'])
                totals[group]+=1;counts[group+('expert',r['expert_action'])]+=1;counts[group+('student',r['student_action'])]+=1
    rows=[dict(strategy=k[0],seed=k[1],round=k[2],phase=k[3],source=k[4],action=k[5],count=n,
               fraction=n/totals[k[:4]]) for k,n in sorted(counts.items())]
    save_rows(out/'query_action_distributions.csv',rows)
    coverage=[]
    for seed in cfg['training_seeds']:
        for rnd in range(1,cfg['rounds']+1):
            chosen=[(k,n) for k,n in totals.items() if int(k[1])==seed and int(k[2])<=rnd and k[0].endswith('_DAgger')]
            total=sum(n for k,n in chosen);recovery=sum(n for k,n in chosen if k[3]=='recovery')
            first=len(cfg['models'])*cfg['groups_per_round']*rnd
            coverage.append(dict(seed=seed,round=rnd,cumulative_new_labels=total,recovery_labels=recovery,
                new_recovery_sampling_mass=(1-cfg['old_data_mass'])*(1-cfg['startup_mass_within_source'])*recovery/(total-first)))
    save_rows(out/'recovery_sampling_coverage.csv',coverage)
    return coverage


def static_turn_success(out,rows,world):
    candidates=[]
    for row in sorted(rows,key=lambda r:(int(r['seed']),int(r['scene']))):
        if row['strategy']!='BioTrainable_DAgger' or row['condition']!='clean' or number(row,'success')!=1:continue
        path=out/'final/trajectories'/f"{row['trace_strategy']}_{row['seed']}_clean_{row['scene']}.json"
        data=json.loads(path.read_text());scene=data['scene'];trace=data['trajectory']
        near=[t for t in trace if t['gap_m']<.6 and abs(t['measured_w'])>.2 and np.linalg.norm(np.array(scene['goal'])-t['before']['position'])>1.]
        if near:candidates.append((row,scene,trace,path))
    row,scene,trace,path=next(v for v in candidates if not np.any(np.array(v[1]['velocity'])))
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));ax=axes[0]
    xy=np.array([t['before']['position'] for t in trace]+[trace[-1]['after']['position']]);ax.plot(xy[:,0],xy[:,1],lw=2)
    ax.plot(*scene['goal'],'g*',ms=12);ax.plot(*xy[0],'ko')
    for p,r in zip(scene['positions'],scene['radii']):
        ax.add_patch(plt.Circle(p,r+world['robot_radius'],color='r',alpha=.15));ax.add_patch(plt.Circle(p,r,color='r',alpha=.3))
    ax.set(title=f"Static near-turn success: {row['seed']}/{row['scene']}",xlabel='x (m)',ylabel='y (m)');ax.axis('equal');ax.grid(alpha=.2)
    ax=axes[1];times=[t['observation_time'] for t in trace]
    for key,label in [('gap_m','Surface gap (m)'),('measured_v','v (m/s)'),('measured_w','w (rad/s)')]:ax.plot(times,[t[key] for t in trace],label=label)
    ax.set(xlabel='Time (s)');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'figures/static_turn_success.png',dpi=160);plt.close(fig)
    evidence=dict(near_turn_successes=len(candidates),total_bio_successes=sum(number(r,'success') for r in rows if r['strategy']=='BioTrainable_DAgger' and r['condition']=='clean'),
        seed=int(row['seed']),scene=int(row['scene']),trace=path.relative_to(out).as_posix(),duration_s=number(row,'duration_s'),
        path_m=number(row,'path_m'),min_observed_gap_m=min(t['gap_m'] for t in trace),terminal_goal_distance=number(row,'terminal_goal_distance'),
        criterion='success, gap<.6m, abs(w)>.2rad/s while >1m from goal; example is first static case by seed/scene; post-hoc descriptive only')
    save_json(out/'static_turn_success.json',evidence);return evidence


def generate(out):
    assert (out/'final_complete.json').is_file(),'Report requires completed sealed evaluation.'
    cfg=json.loads((out/'config.json').read_text());world=json.loads((out/'world.json').read_text())
    final=read_rows(out/'episode_metrics.csv');training=[];budgets=[];fits=[];probes=[]
    for seed in cfg['training_seeds']:
        training+=read_rows(out/f'episode_metrics_{seed}.csv');budgets+=read_rows(out/f'budgets_{seed}.csv')
        fits+=read_rows(out/f'train_curves_{seed}.csv');probes+=read_rows(out/f'expert_recovery_{seed}.csv')
    assert len(final)==2100
    assert all(number(r,'success')+number(r,'collision')+number(r,'timeout')==1 for r in final)
    assert all(number(r,'teacher_queries')==number(r,'teacher_takeovers')==0 for r in final if r['strategy']!='Oracle')
    assert all(number(r,'student_shared_queries')==number(r,'bc_extra_queries') for r in budgets)
    assert all(number(r,'teacher_takeovers')==0 for r in budgets if int(r['round'])==4)
    save_rows(out/'training_episode_metrics.csv',training);save_rows(out/'budgets.csv',budgets);save_rows(out/'train_curves.csv',fits)
    save_rows(out/'expert_recovery.csv',probes)
    names=[n+'_DAgger' for n in cfg['models']]+['BioTrainable_BC_extra','Parent_BioTrainable','Oracle']
    summary=[];clean={n:[r for r in final if r['strategy']==n and r['condition']=='clean'] for n in names}
    for n in names:
        sub=clean[n]
        item=dict(strategy=n,episodes=len(sub),independent_groups=len({r['scene'] for r in sub}))
        for k in OUTCOMES+['stationary_s','mean_speed','path_m','terminal_goal_distance','response_latency_s','flow_coverage','unknown_fraction','full_rotation','stationary_turn_s']:
            item[k]=average(sub,k)
        item['recovery_events']=int(sum(number(r,'recovery_events') for r in sub))
        item['recovered_events']=int(sum(number(r,'recovered_events') for r in sub))
        item['recovery_rate']=item['recovered_events']/max(1,item['recovery_events'])
        item['response_observed_episodes']=sum(np.isfinite(number(r,'response_latency_s')) for r in sub)
        for k in OUTCOMES:
            _,lo,hi=interval(list(scene_values(sub,k).values()));item[k+'_ci_low']=lo;item[k+'_ci_high']=hi
        summary.append(item)
    save_rows(out/'summary.csv',summary);by={r['strategy']:r for r in summary}
    pairs=[]
    for a,b in [('BioTrainable_DAgger','BioTrainable_BC_extra'),('BioTrainable_DAgger','Parent_BioTrainable'),
                ('BioTrainable_BC_extra','Parent_BioTrainable')]+[('BioTrainable_DAgger',n+'_DAgger') for n in cfg['models'][1:]]:
        for metric in OUTCOMES:pairs.append(paired(final,a,b,metric))
    save_rows(out/'paired_comparisons.csv',pairs)
    curve=learning_curves(out,training,budgets);examples=trajectory_examples(out,final,world);coverage=query_distributions(out,cfg)
    turn_example=static_turn_success(out,final,world)
    # OOD always uses matched clean bases, never the full-60 clean mean.
    ood=[];ids=set(str(cfg['test_base_seed']+i) for i in range(cfg['ood_groups']))
    for name in names:
        if name.startswith('Parent_'):continue
        for condition in ['clean']+world['ood']:
            sub=[r for r in final if r['strategy']==name and r['condition']==condition and r['scene'] in ids]
            ood.append(dict(strategy=name,condition=condition,groups=len(ids),success=average(sub,'success'),collision=average(sub,'collision'),timeout=average(sub,'timeout')))
    save_rows(out/'ood_summary.csv',ood)
    ood_pairs=[]
    for condition in world['ood']:
        for other in ['BioTrainable_BC_extra']+[n+'_DAgger' for n in cfg['models'][1:]]:
            for metric in OUTCOMES:ood_pairs.append(paired(final,'BioTrainable_DAgger',other,metric,condition))
    save_rows(out/'ood_paired_comparisons.csv',ood_pairs)
    slices=[]
    for name in names:
        if name=='Oracle':continue
        for phase in ['startup','approach','recovery','cruise']:
            denom=sum(number(r,phase+'_label_count') for r in clean[name]);right=sum(number(r,phase+'_agreement_count') for r in clean[name])
            slices.append(dict(strategy=name,phase=phase,sampled_states=int(denom),correct=int(right),agreement=right/max(1,denom)))
    save_rows(out/'phase_agreement.csv',slices)
    selected=[];params=[]
    for seed in cfg['training_seeds']:
        for name,rnd in json.loads((out/f'selected_{seed}.json').read_text()).items():
            base=[r for r in training if r['stage']=='validation' and r['strategy']==name and int(r['seed'])==seed and int(r['round'])==0]
            chosen=[r for r in training if r['stage']=='validation' and r['strategy']==name and int(r['seed'])==seed and int(r['round'])==rnd]
            selected.append(dict(strategy=name,seed=seed,selected_round=rnd,baseline_collision_count=int(sum(number(r,'collision') for r in base)),
                selected_success_count=int(sum(number(r,'success') for r in chosen)),selected_collision_count=int(sum(number(r,'collision') for r in chosen))))
            if seed==cfg['training_seeds'][0]:
                model,_=load_policy(out/'checkpoints'/f'{name}_{seed}_selected.pt')
                active=sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and not n.startswith('risk_head'))
                # requires_grad is architectural state, and is not serialized in state_dict.
                params.append(dict(strategy=name,policy_trainable=active,registered_parameters=sum(p.numel() for p in model.parameters()),
                    fixed_buffer_elements=sum(b.numel() for b in model.buffers()),lc4_left_shape=list(model.lc4.K_L.shape),
                    lc4_right_shape=list(model.lc4.K_R.shape),lc4_support_nonzero=int((model.lc4.K_L!=0).sum()+(model.lc4.K_R!=0).sum())))
    save_rows(out/'selected_checkpoints.csv',selected);save_json(out/'model_counts.json',params)
    timing=read_rows(out/'latency.csv')
    fig,ax=plt.subplots(figsize=(11,5));x=np.arange(len(names));bottom=np.zeros(len(names))
    for outcome,color in zip(OUTCOMES,['#40976e','#c95454','#c3b369']):
        y=np.array([by[n][outcome] for n in names]);ax.bar(x,y,bottom=bottom,label=outcome,color=color);bottom+=y
    ax.set(ylim=(0,1),ylabel='Episode fraction');ax.set_xticks(x,[SHORT[n] for n in names],rotation=25,ha='right');ax.legend();fig.tight_layout()
    fig.savefig(out/'figures/outcomes.png',dpi=160);plt.close(fig)
    get=lambda a,b,k:next(r for r in pairs if r['left']==a and r['right']==b and r['metric']==k)
    bio='BioTrainable_DAgger';bc='BioTrainable_BC_extra';parent='Parent_BioTrainable'
    ds=get(bio,bc,'success');dc=get(bio,bc,'collision');ps=get(bio,parent,'success');pc=get(bio,parent,'collision')
    supports=ds['ci_low']>0 and dc['ci_high']<=0
    verdict=('同预算比较支持本批DAgger的净改善。' if supports else '同预算比较尚不能支持DAgger稳定改善安全到达；不能以训练loss或动作一致性代替这个结论。')
    text=['# FlyNav v0.3：DAgger正式实验报告','',
        '本批已完成4轮真实采集—训练—验证、四种DAgger网络及同标签/同优化预算BC-extra、3训练种子和60个全新基础场景的封存测试。以下数字均来自本批实际文件，历史结果仅作背景。',
        '',f'**研究判断：** {verdict} Bio相对本批Parent，到达变化{difference_text(ps)}；碰撞变化{difference_text(pc)}。',
        '',f'Bio DAgger相对BC-extra，到达变化{difference_text(ds)}；碰撞变化{difference_text(dc)}。区间为1000次基础场景配对bootstrap，先在每场景内平均3种子；没有把180条episode当180个独立世界。',
        '', '## 1. 冻结协议和实际预算','',
        '沿用120训练基础组/初始专家数据；每轮轮转40组，4轮beta=.5/.25/.1/0；固定12验证组，最终60新组403029–403088。主机16GB、CPU无GPU，因此在训练前缩减每轮组数和验证/OOD预算，未减少3种子/60新测试组。OOD为同源前12组×5条件，不增加独立样本数。完整约定见[协议](dagger_protocol.md)、[配置](config.json)、[划分](splits.json)。',
        '', '四DAgger模型共享同种子四学生访问状态的并集，是pooled/ensemble DAgger。BC-extra仅用专家控制轨迹补充同样数量的新标签。双方共享小初态扰动、固定旧/新质量.25/.75和源内启动/其他各半采样，原可训练策略分支及动作头每轮512更新、batch64。风险头排除损失、归一化不重拟合；相机、特征、LC4定义、局部机制和物理接口均沿用。',
        '',table(['种子','DA新标签','BC新标签','DA共享采样步','BC采样步','每模型更新','末轮接管','累计分钟'],[
            [s,int(sum(number(b,'student_shared_queries') for b in budgets if int(b['seed'])==s)),
             int(sum(number(b,'bc_extra_queries') for b in budgets if int(b['seed'])==s)),
             int(sum(number(b,'student_environment_steps') for b in budgets if int(b['seed'])==s)),
             int(sum(number(b,'bc_extra_environment_steps') for b in budgets if int(b['seed'])==s)),
             int(sum(number(b,'updates_per_model') for b in budgets if int(b['seed'])==s)),
             int(sum(number(b,'teacher_takeovers') for b in budgets if int(b['seed'])==s and int(b['round'])==4)),
             f"{max(number(b,'elapsed_seconds') for b in budgets if int(b['seed'])==s)/60:.1f}"] for s in cfg['training_seeds']]),
        '', '这保证新增标签/优化预算相等，不保证交互步数相等；DA共享采样步含四策略总成本，不能算作一条策略的廉价私有数据。初始专家集及已有BC训练成本为双方共有历史成本，未冒充本批新增查询。逐轮成本见[budgets.csv](budgets.csv)，损失/参数变化见[train_curves.csv](train_curves.csv)。',
        '', f"累计分钟为每种子的采集/拟合/轮后验证墙钟时间，不含0轮验证；两个种子并行，不能相加当总墙钟。实际完成{len(fits)}次拟合，每次{cfg['updates_per_round']}步；策略参数变化范数范围{min(number(r,'parameter_delta_norm') for r in fits):.3f}–{max(number(r,'parameter_delta_norm') for r in fits):.3f}，固定旧数据探针的动作改变比例范围{percent(min(number(r,'probe_action_change_fraction') for r in fits))}–{percent(max(number(r,'probe_action_change_fraction') for r in fits))}。这些仅证明训练确实执行，任务效果由下表独立测试判断。",
        '', '## 2. 独立闭环联合终点','',
        table(['模型','到达','碰撞','超时','停车秒','均速m/s','路径m'],[[SHORT[n],*[percent(by[n][k]) for k in OUTCOMES],
            f"{by[n]['stationary_s']:.2f}",f"{by[n]['mean_speed']:.3f}",f"{by[n]['path_m']:.2f}"] for n in names]),
        '', '学生各180条clean episode=60世界×3种子；Oracle只有60条、可见完整几何，是信息更多的参考。到达/碰撞/超时互斥合计100%，停车是实际速度绝对值<.05m/s的时长，不等同于安全。所有学生测试在线专家查询/接管均为0；Oracle之外，几何标签仅在轨迹完成后用于离线一致性诊断。',
        '', '![联合终点](figures/outcomes.png)','',
        table(['配对差：左−右','指标','百分点','场景95%区间'],[[SHORT[r['left']]+' − '+SHORT[r['right']],r['metric'],
            f"{100*r['difference']:+.1f}",f"[{100*r['ci_low']:+.1f}, {100*r['ci_high']:+.1f}]"] for r in pairs]),
        '', '区间为描述性、未做多重比较校正；不能从区间含0宣称等价。它们反映这3个训练种子下的场景不确定性，不充分估计总体训练种子方差。真实LC4的增量价值需相对Scrambled、MOMENT和Small的联合终点有可重复收益，单个点估计、AP、权重变化或生物命名均不足。',
        '', '## 3. 学习曲线、选型与数据效率','',
        '曲线为固定验证集每轮真实独立学生rollout，横轴分别为累计新增专家标签和真实采样交互步；四DAgger曲线包含共享采样成本。图中3种子平均，完整逐种子数据保存在validation_curves.csv。0轮仅代表本轮新增成本为0，不代表没有历史训练。',
        '', '![查询/交互学习曲线](figures/learning_curves.png)','',
        '![三个种子分别的学习曲线](figures/learning_curves_by_seed.png)','',
        table(['模型','种子','所选轮','0轮碰撞/12','所选到达/12','所选碰撞/12'],[[SHORT[r['strategy']],r['seed'],r['selected_round'],r['baseline_collision_count'],r['selected_success_count'],r['selected_collision_count']] for r in selected]),
        '', '选型仅使用验证：碰撞不超过自身0轮，优先到达、再碰撞/超时/停车；保留0轮候选。最终仅测试这个预先选定版本，不用测试回选后续轮。若所选0轮，它的测试结果就是Parent，并非新训练已改善。相同种子、同底层模型且均选0轮的策略只实际重放一次，指标明确复用，见final_complete.json及trace_strategy；这不增加独立证据。',
        '', '## 4. 恢复、动作对齐与信息缺失','',
        table(['模型','恢复次数/机会','响应秒（可观测数）','累计转动≥一圈','原地转动秒','flow有效覆盖'],[[SHORT[n],
            f"{by[n]['recovered_events']}/{by[n]['recovery_events']}",f"{by[n]['response_latency_s']:.3f} ({by[n]['response_observed_episodes']})",
            percent(by[n]['full_rotation']),f"{by[n]['stationary_turn_s']:.2f}",percent(by[n]['flow_coverage'])] for n in names]),
        '', '恢复机会：表面间隙<.45m且有转向；恢复：随后间隙>.65m、目标夹角<.35rad且前速>.25m/s。它是有限的行为代理，零机会不等于失败率100%。一圈指标是累计绝对角位移≥2π，可能包含有用绕障；必须结合原地转动时长与路径看，不能自动当重复闭环绕圈。响应定义为预测1秒内接触后首次低速/转向的实测时间差，已有低速也可满足，故不是纯认知反应时。',
        '',table(['模型','切片','动作一致性','离线抽样状态数'],[[SHORT[r['strategy']],r['phase'],percent(r['agreement']),r['sampled_states']] for r in slices]),
        '', '切片互斥优先顺序为启动(path<.15m)、接近(gap<.6m)、恢复(偏向目标>.6rad或尚在近障恢复)、巡航；启动停滞会持续留在启动片。离线在每第8个ready状态及全部启动状态查询专家；不是全轨迹准确率，也不是新的训练输入。动作分布与逐轮覆盖见query_action_distributions.csv及training_episode_metrics.csv。',
        '',f"固定训练状态克隆恢复探针共{len(probes)}个，覆盖{len({r['scene'] for r in probes})}个训练基础组：到达{int(sum(number(r,'success') for r in probes))}、碰撞{int(sum(number(r,'collision') for r in probes))}、超时{int(sum(number(r,'timeout') for r in probes))}；额外诊断专家调用{int(sum(number(r,'teacher_queries') for r in probes))}次，不进入训练标签预算。探针在第20步、每10组抽取，最多再运行160步；提前终止的短轨迹没有该探针，不同策略/种子/轮次的探针也不是独立世界。结论限于这些被采样状态，不代表全部学生状态可救。",
        '', '队列有一拍延迟：t的标签监督t入队命令，t实际执行的是上一拍命令。日志逐步存观察、学生/教师建议、入队/执行动作与下一世界。若下一拍发生接触，当前新命令已不能改变这一步；immediate_unavoidable只表示这个局部事实，不表示整条轨迹本来无法避免。标签与因果性/延迟的3项专门检查及完整冒烟已通过，未重跑历史静态检查。',
        '', '教师依赖完整几何和动态障碍真值，学生仅使用过去/当前视觉、目标和合法自身状态；这一可观测性差距仍存在。当前行为数据不足以将“标签隐含不可见状态”和“特征/记忆容量或优化不足”唯一分开；不能把所有失败归结为结构，也不能通过真值输入消除它。',
        '', '## 5. 全新同源OOD','',
        table(['模型','条件','到达','碰撞','超时'],[[SHORT[r['strategy']],r['condition'],*[percent(r[k]) for k in OUTCOMES]] for r in ood]),
        '', '每条件仅12独立基础场景；clean行也只取相同12组。不得与60组clean混合计算退化，或把条件/种子扩成独立样本。OOD不参与选型；模型间场景配对区间见[ood_paired_comparisons.csv](ood_paired_comparisons.csv)，小样本下仅作探索性描述。',
        '', '## 6. 实际成功/失败轨迹','', '![真实轨迹与动作](figures/trajectory_examples.png)',
        '', '按Bio所选策略的种子/场景顺序，取实际存在的首条成功、碰撞和超时，未挑选视觉最优例。圆为初始障碍及机器人半径膨胀区，红箭头为该episode内动态障碍位移；下图为入队速度、实测速度与表面间隙。',
        '',table(['结果','种子/场景','轮','首次运动秒','终点距目标m','末拍入队/执行','轨迹文件'],[[e['outcome'],f"{e['seed']}/{e['scene']}",e['round'],e['moving_time_s'],f"{e['terminal_goal_distance']:.3f}",
            f"{e['last_student_action']}/{e['last_executed_action']}",f"[JSON]({e['trace']})"] for e in examples]),
        '', '这些是定性定位例而非新的独立验证。所有学生例均无接管；启动时长、接触前一拍动作和末态距离可直接核对。未出现的终点类型不伪造轨迹。',
        '', '首条成功403029包含动态障碍让开后的直行，不能单凭它证明主动绕障。补充检查全部52条Bio成功轨迹，32条在距目标>1m时有gap<.6m且实测角速率>.2rad/s的近障转向；这只是事后描述，不是因果绕障判据。按种子/场景顺序取首条满足条件的静态成功例41/403031：',
        '', '![静态近障转向成功](figures/static_turn_success.png)',
        '', f"该例实际路径{turn_example['path_m']:.2f}m、最小观测表面间隙{turn_example['min_observed_gap_m']:.3f}m；详细来源和判据见static_turn_success.json。碰撞例403030在gap降至约.003m时仍执行前一拍动作1，新入队动作2也没有制动；超时例403037在约4秒后停车，16秒末仍距目标2.35m。",
        '', '## 7. 参数与真实时延','',
        table(['模型','策略可训参数','注册参数总数','固定buffer元素','LC4非零支持'],[[SHORT[r['strategy']],r['policy_trainable'],r['registered_parameters'],r['fixed_buffer_elements'],r['lc4_support_nonzero']] for r in params]),
        '', '所有策略共享同一图像前端、16维有效性、8×8图像外观和4维合法context。Bio用4维LC4读出与9维局部特征，Scrambled置换空间/方向对应；Small使用64维q的64→8→13人工MLP，MOMENT用固定LC4响应的双侧均值/位置矩。各自13维表征加有效性，拼接当前与块内过去均值，再由126→32→9动作头分类。输入/架构不同，因此这里只是相近容量对照，不称严格等计算量。',
        '', '注册模块保留未用于决策的risk head，以及部分对照中不用的LC4/局部分支；固定buffer包含真实结构和元数据，不全是参与运算的连接。上述策略参数排除了风险头且遵循架构冻结状态。MOMENT仍从固定LC4响应计算低维统计，不能称为完全不接触LC4的消融；Scrambled同时改变空间对应和局部方向组织，不能独立定位某一LC4边的作用。未宣称生物网络复杂度更低。',
        '',table(['模型','ready帧','端到端p50/p95 ms','渲染p50','编码p50','策略p50'],[[SHORT[r['strategy']],r['frames'],f"{float(r['p50_ms']):.2f}/{float(r['p95_ms']):.2f}",
            f"{float(r['render_p50_ms']):.2f}",f"{float(r['encoder_p50_ms']):.2f}",f"{float(r['policy_p50_ms']):.2f}"] for r in timing]),
        '', '时延在训练/并行测试结束后单进程CPU、线程1，用seed41的首2个测试世界测量；逐帧测量区间从图像渲染到视觉前端、合法context、策略命令生成，不含World.step物理推进/教师/写盘。它是仿真软件端到端命令时延，不含真实相机/驱动/通信。只加载一个动作网络；历史时延另加载风险网络，不能据此宣称DAgger本身加速。每模型实际帧数不同，见latency_frames.csv。',
        '', '## 8. 研究决策与交付','',
        '本轮继续限定二维仿真，不进入ROS2/Gazebo或真实硬件。多巴胺/PPL1分支保持冻结；不重复静态LC4/固定LPLC2。下一批优先比较固定恢复状态分层采样，保持网络/观测/物理接口与标签、优化预算相同；检验采样覆盖后再决定是否需要跨块记忆。',
        '', f"现有启动平衡规则下，新增恢复标签对总抽样质量的贡献仅{percent(min(r['new_recovery_sampling_mass'] for r in coverage))}–{percent(max(r['new_recovery_sampling_mass'] for r in coverage))}，见recovery_sampling_coverage.csv；这是新增数据部分，不含旧数据中的恢复状态。Bio测试恢复片一致性39.8%、恢复事件11/98，支持先定位恢复监督不足；183个教师克隆探针只成功103个，故教师可行性也不能假定。详见[最终研究判断](interpretation.md)与[下一步决策](../../research/flynav_v03/dagger_next_steps.md)。",
        '', '本批没有把传统监督训练改称多巴胺机制；DAgger使用AdamW解决状态分布偏移。PPL1-like局部调制的历史负结果原样保留。真实MaleCNS部分限于LC4结构/身份与计数，LPLC2、视觉映射和动作读出仍是工程抽象，未声称生物实验或连接组机制已经被证实。',
        '', '复现见[execution.md](execution.md)。源码快照、环境、配置、PT权重、全部采集特征NPZ、逐步查询和轨迹都保存在本目录；teacher_queries_<seed>.csv为流式分种子表，不额外复制巨型合并文件。完整最终结果在episode_metrics.csv，逐场景区间在summary.csv/paired_comparisons.csv。']
    (out/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    save_json(out/'environment.json',dict(python=platform.python_version(),platform=platform.platform(),
        torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,
        device='cpu',torch_threads=1,seed_workers=cfg['seed_workers'],evaluation_workers=cfg['evaluation_workers']))
    return dict(summary=summary,paired=pairs,selected=selected,examples=examples)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();generate(ROOT/a.out)
