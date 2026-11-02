"""Read each finished stage once; assemble paired results and necessary figures."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/nav_mechanism_v1'

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')

def trace_for(row):
    with (ROOT/row['trial_directory']/'trajectory.csv').open() as stream:
        return [{k:float(v) for k,v in r.items() if k in ('stamp','elapsed','x','y','yaw','v','omega','distance')}
            for r in csv.DictReader(stream) if float(r['elapsed'])>=0 and
            (row['arrival_time'] is None or float(r['elapsed'])<=row['arrival_time'])]

def review_stage(stage):
    folder=BASE/(stage+'_20261026');rows=read(folder/'summary.json')
    refs={r['task_id']:r for r in read(ROOT/'results/nav_structure_v1/p1_complete_20261026/summary.json') if r['profile']=='ours_neural_v9'}
    reviewed=[]
    for row in rows:
        trial=next(p for p in folder.glob('*_'+row['task_id']+'_'+row['profile']+'_balanced') if p.is_dir())
        item=dict(row,stage=stage.split('_')[0],trial_directory=trial.relative_to(ROOT).as_posix(),
            result_source=(folder/'summary.json').relative_to(ROOT).as_posix(),
            reference_trial=refs[row['task_id']]['trial_directory'],
            reference_time_cost_s=refs[row['task_id']]['time_cost'],
            delta_time_cost_s=row.get('time_cost',0)-refs[row['task_id']]['time_cost'] if row['trial_valid'] else None)
        if not row['trial_valid']:
            reviewed.append(item);continue
        trace=trace_for(item);decisions=read(trial/'decisions.json')
        begin=trace[0]['stamp']-trace[0]['elapsed']
        models=[d for d in decisions if d.get('activity',{}).get('model_called') and 'mechanism' in d['activity']]
        entered=[t for t in trace if row['scene']=='M3' and .65<t['x']<1.45 and abs(t['y'])<.55]
        detours=[d for d in models if d['activity']['mechanism']['temporary_detour_applied']]
        samples=[]
        for label,point in [('first',trace[0])]+[(f'first_x_{x}',next((t for t in trace if t['x']>=x),None)) for x in (.45,.65,1.45)]+[('U_entry',entered[0] if entered else None)]:
            if point is None:continue
            d=min(models,key=lambda d:abs(d['frame_stamp']-point['stamp']))
            samples.append(dict(label=label,elapsed=point['elapsed'],x=point['x'],y=point['y'],
                diagnostic=d['activity']['mechanism'],candidate=d['candidate'],final=d['final'],reason=d['reason']))
        item['mechanism_review']=dict(entered_U=bool(entered) if row['scene']=='M3' else None,first_U_entry_s=entered[0]['elapsed'] if entered else None,
            last_xy=[trace[-1]['x'],trace[-1]['y']],minimum_goal_distance_m=min(t['distance'] for t in trace),
            model_frames=len(models),continuous_tangent_max=max(d['activity']['mechanism']['continuous_tangent_norm'] for d in models),
            cancellation_fallback_frames=sum(d['activity']['mechanism']['cancellation_fallback'] for d in models),
            temporary_detour_frames=len(detours),first_detour_s=detours[0]['frame_stamp']-begin if detours else None,
            neural_reset_count=max(d['activity']['mechanism']['neural_reset_count'] for d in models),
            max_raw_used_turn_difference=max(abs(d['activity']['mechanism']['raw_neural_turn']-d['activity']['mechanism']['steer_used']) for d in models),
            model_time_values=sorted({d['activity']['model_time_per_tick'] for d in models}),samples=samples)
        reviewed.append(item)
    write(folder/'stage_review.json',reviewed)
    compact=[dict(task=r['task_id'],valid=r['trial_valid'],success=r['success'],time=r.get('time_cost'),
        delta=r['delta_time_cost_s'],mechanism={k:v for k,v in r.get('mechanism_review',{}).items() if k!='samples'}) for r in reviewed]
    print(json.dumps(compact,indent=2))

def final():
    out=BASE/'complete_20261026';out.mkdir(exist_ok=True)
    decision=read(BASE/'decision.json');attempts=read(BASE/'attempts.json')
    new=[r for folder in sorted(BASE.glob('*_20261026')) if (folder/'stage_review.json').exists() for r in read(folder/'stage_review.json')]
    for row in new:
        if row['scene']!='M3' and 'mechanism_review' in row:
            row['mechanism_review'].update(entered_U=None,first_U_entry_s=None)
            row['mechanism_review']['samples']=[s for s in row['mechanism_review']['samples'] if s['label']!='U_entry']
    refs=[dict(r,stage='original',result_source='results/nav_structure_v1/p1_complete_20261026/summary.json',
        delta_time_cost_s=0.) for r in read(ROOT/'results/nav_structure_v1/p1_complete_20261026/summary.json')
        if r['profile']=='ours_neural_v9' and r['task_id'] in {n['task_id'] for n in new}]
    rows=refs+new
    if decision.get('branch')=='N0':
        folder=ROOT/'results/nav_structure_v1/p1s_maps_20261026'
        for r in read(folder/'summary.json'):
            if r['profile']=='ours_neural_none' and r['task_id'].startswith(('M0_','M3_')):
                trial=next(p for p in folder.glob('*_'+r['task_id']+'_'+r['profile']+'_balanced') if p.is_dir())
                original=next(o for o in refs if o['task_id']==r['task_id'])
                rows.append(dict(r,stage='none',result_source=(folder/'summary.json').relative_to(ROOT).as_posix(),
                    trial_directory=trial.relative_to(ROOT).as_posix(),delta_time_cost_s=r['time_cost']-original['time_cost']))
    write(out/'selected_results.json',rows)
    fields=['stage','task_id','profile','trial_valid','success','status','failure_reason','time_cost_s','delta_vs_original_s',
        'sim_elapsed_s','collision','stagnant_time_s','compute_deadline_fraction','entered_U','first_detour_s',
        'odom_coverage_verified','raw_scan_coverage_verified','contact_coverage_verified','trial_directory','result_source']
    with (out/'paired_results.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in rows:
            m=r.get('mechanism_review',{})
            writer.writerow(dict(stage=r['stage'],task_id=r['task_id'],profile=r['profile'],trial_valid=r['trial_valid'],
                success=r['success'],status=r.get('status'),failure_reason=r['failure_reason'],time_cost_s=r.get('time_cost'),
                delta_vs_original_s=r['delta_time_cost_s'],collision=r.get('collision'),stagnant_time_s=r.get('stagnant_time_s'),
                sim_elapsed_s=r.get('sim_elapsed_s'),odom_coverage_verified=r.get('odom_coverage_verified'),
                raw_scan_coverage_verified=r.get('raw_scan_coverage_verified'),contact_coverage_verified=r.get('contact_metrics',{}).get('contact_coverage_verified'),
                compute_deadline_fraction=r.get('compute_deadline_fraction'),entered_U=m.get('entered_U'),
                first_detour_s=m.get('first_detour_s'),trial_directory=r['trial_directory'],result_source=r['result_source']))
    stages=['original','C','T','N']+(['none','N0'] if decision.get('branch')=='N0' else ['P'] if decision.get('branch')=='P' else [])
    lines=['# 机制探索实测结果','',f"2026-10-26；实际启动 {len(attempts)}/26 次，其中 {sum(r['trial_valid'] for r in new)} 次有效，{sum(not r['trial_valid'] for r in new)} 次基础设施或时序无效。核心计划 18 个条件实际取得 15 个有效结果，N 的三个 M3 按停止条件未执行；计划次数不是完成次数。原图参照复用 P1。",'',
        '| 条件/配置 | M0 无碰撞成功（平均时间代价） | M3 无碰撞成功（平均时间代价） |',
        '|---|---|---|']
    aggregate=[]
    for stage in stages:
        cells=[]
        for scene in ('M0','M3'):
            group=[r for r in rows if r['stage']==stage and r['scene']==scene]
            valid=[r for r in group if r['trial_valid']]
            cell=f"{sum(r['success'] for r in valid)}/{len(valid)}（{statistics.mean(r['time_cost'] for r in valid):.3f} s）" if valid else '未执行'
            if len(valid)<len(group):cell+=f'；另 {len(group)-len(valid)} 次基础设施失败'
            cells.append(cell)
            aggregate.append(dict(stage=stage,scene=scene,valid=len(valid),successes=sum(r['success'] for r in valid),
                mean_time_cost_s=statistics.mean(r['time_cost'] for r in valid) if valid else None))
        lines.append('| '+stage+' | '+' | '.join(cells)+' |')
    write(out/'condition_summary.json',aggregate)
    lines+=['',*decision['findings'],'','分支判断：'+decision['branch_reason'],'',
        'N 的反复静息启动会改变冻结读出的工作状态分布。退化可来自历史丢失或启动瞬态/读出失配；M0 参照不能彻底排除后者。本轮不能据此宣称长期导航记忆或真实连线的独立因果贡献。单项干预未做完整交叉，不能排除冗余或交互。','',
        '下一步：'+decision['next_step'],'','![M3 三实例实际轨迹](m3_trajectories.png)','',
        '![Q1 转向与策略时序](mechanism_timeseries.png)','',
        '时序图使用实际诊断中的主转向，位置在滤波和公共保护之前；原图 heading 由同次轨迹按时间对齐。它不代表最终执行命令。M3 的差异在临时绕行启动前已经出现；N 的 M0 跟踪异常不能区分历史丢失与冻结读出失配。','',
        '逐任务配对时间差、失败原因与精确来源见 [paired_results.csv](paired_results.csv)；全部启动和未执行条件见 [execution.md](execution.md)。有效算法失败均保留 60 秒代价；无效尝试的原始代价与实际时长保留，但不并入机制成功率或均值。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    execution=['# 本轮执行记录','',f'总启动 {len(attempts)} 次；核心计划 18 次；硬上限 26 次。各项 M0 先于 M3。账本在 run_trial 前落盘，未完成启动同样计数。','',
        '沿用 Ubuntu-24.04、现有 .venv、Jazzy/Harmonic、C++ 内核及匹配冻结读出。无训练、调参、预热、扩图或旧 P2—P4。',
        '第 8 节的一次局部校验使用合成观测，不是导航 trial；结果见 ../local_check.json。准备时出现 Python 路径、shell 环境传递和 WSL 普通用户写目录权限问题；改用项目 shell 入口与 WSL root 后通过，未启动仿真，不计 trial。','',
        '| 启动序号 | 批次 | 任务 | 配置 | 状态/失败 |','|---|---|---|---|---|']
    for a in attempts:
        execution.append(f"| {a['number']} | {a['batch']} | {a['task_id']} | {a['profile']} | {a['state']}；valid={a.get('trial_valid')}；success={a.get('success')}；{a.get('failure_reason') or ''} {a.get('driver_error') or ''} |")
    execution+=['','未执行与原因：',*decision['unexecuted'],'',
        '阶段判断与冻结：每阶段使用该批 protocol.json、manifest、source/、source_record.json 和 complete.json；源码批内直接字节比较。原始轨迹、接触、完整性、候选/最终命令和保护原因沿用既有 trial 记录。分析程序另存本交付目录。',
        '参考：results/nav_structure_v1/p1_complete_20261026（逐条 trial_directory 指向原始批次）；必要时的 none 参照来自 p1s_maps_20261026。没有复制或改写历史结果。','',
        '分支：'+decision['branch_reason']]
    if decision.get('execution_notes'):execution+=['',*decision['execution_notes']]
    (out/'execution.md').write_text('\n'.join(execution)+'\n',encoding='utf-8')
    import shutil
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    shutil.copy2(BASE/'decision.json',out/'decision.json')
    plot(rows,out)
    plot_timing(rows,out)
    print('\n'.join(lines[:12]));print(out)

def plot(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Circle
    tasks={t['task_id']:t for t in read(ROOT/'profiles/experiments/nav_mechanism_v1/C.json')['tasks']}
    colors={'original':'black','C':'#2166ac','T':'#d6604d','N':'#1b9e77','none':'#777777','N0':'#984ea3','P':'#984ea3'}
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),constrained_layout=True)
    for q,ax in enumerate(axes):
        key=f'M3_Q{q}_normal';task=tasks[key]
        for ob in task['obstacles']:
            x,y=ob['xy'];sx,sy=ob['size'];ax.add_patch(Rectangle((x-sx/2,y-sy/2),sx,sy,color='.8'))
        ax.add_patch(Rectangle((.65,-.55),.8,1.1,fill=False,linestyle=':',edgecolor='.6'))
        ax.add_patch(Circle(task['goal_xy'],.25,fill=False,linestyle=':',edgecolor='black'))
        for r in rows:
            if r['task_id']!=key or not r['trial_valid']:continue
            trace=trace_for(r)
            ax.plot([t['x'] for t in trace],[t['y'] for t in trace],label=f"{r['stage']} ({'arrived' if r['success'] else r['failure_reason']})",color=colors[r['stage']],linewidth=1.5)
        ax.plot(*task['spawn_xy_yaw'][:2],'kx');ax.plot(*task['goal_xy'],'k*')
        ax.set(title=f'M3 Q{q}',xlabel='x (m)',ylabel='y (m)',aspect='equal',xlim=(-.15,2.8),ylim=(-1.25,1.25));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(out/'m3_trajectories.png',dpi=160);plt.close(fig)

def plot_timing(rows,out):
    import numpy as np
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    colors={'original':'black','C':'#2166ac','T':'#d6604d','N':'#1b9e77'}
    for col,(task,stages,limit) in enumerate([('M3_Q1_normal',('original','C','T'),24),('M0_Q1_normal',('original','N'),60)]):
        for stage in stages:
            row=next(r for r in rows if r['stage']==stage and r['task_id']==task and r['trial_valid'])
            trace=trace_for(row);begin=trace[0]['stamp']-trace[0]['elapsed']
            decisions=[d for d in read(ROOT/row['trial_directory']/'decisions.json') if d.get('activity',{}).get('model_called') and 'desired' in d['activity']]
            times=[d['frame_stamp']-begin for d in decisions]
            if stage=='original':
                headings=np.interp([d['frame_stamp'] for d in decisions],[t['stamp'] for t in trace],np.unwrap([t['yaw'] for t in trace]))
                desired=[d['activity']['desired'] for d in decisions]
                steer=[d['activity']['cx_steer'] for d in decisions]
            else:
                mechanism=[d['activity']['mechanism'] for d in decisions]
                headings=[m['heading'] for m in mechanism];desired=[m['desired'] for m in mechanism];steer=[m['steer_used'] for m in mechanism]
                if stage=='T':
                    axes[1,col].fill_between(times,-1.05,1.05,where=[m['temporary_detour_applied'] for m in mechanism],color=colors[stage],alpha=.12,label='T legacy detour active')
            errors=(np.asarray(desired)-headings+math.pi)%(2*math.pi)-math.pi
            axes[0,col].plot(times,errors,color=colors[stage],label=stage,linewidth=1)
            axes[1,col].plot(times,steer,color=colors[stage],label=stage,linewidth=1)
        axes[0,col].set(title=task+(' (N resets every model call)' if col==1 else ''),ylabel='desired - heading (rad)',xlim=(0,limit))
        axes[1,col].set(ylabel='primary steer before filter / guard',xlabel='simulation elapsed (s)',xlim=(0,limit),ylim=(-1.05,1.05))
        for ax in axes[:,col]:ax.grid(alpha=.2);ax.legend(fontsize=8,loc='upper right')
    fig.savefig(out/'mechanism_timeseries.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage');parser.add_argument('--final',action='store_true');args=parser.parse_args()
    if args.stage:review_stage(args.stage)
    if args.final:final()
