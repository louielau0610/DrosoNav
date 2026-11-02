"""Summaries and figures derived only from saved first-batch outputs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.flynav_v03.features import ROOT
from research.flynav_v03.formal import save_rows,dump
from research.flynav_v03.statistics import paired_scene_interval
from research.flynav_v01.collision_test import average_precision


def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def summarize(rows,key):
    output=[]
    for name in dict.fromkeys(r[key] for r in rows):
        for condition in dict.fromkeys(r['condition'] for r in rows if r[key]==name):
            sub=[r for r in rows if r[key]==name and r['condition']==condition]
            record=dict(model=name,condition=condition,episodes=len(sub),scenes=len({r['scene'] for r in sub}))
            for metric in ['success','collision','timeout','stationary_s','mean_speed','path_efficiency_lower_bound',
                           'latency_p50_ms','latency_p95_ms','wall_seconds','unknown_fraction']:
                record[metric]=float(np.mean([float(r[metric]) for r in sub]))
            output.append(record)
    return output


def risk_comparisons(out):
    rows=[];seeds=[41,42,43]
    primary=[dict(np.load(out/f'risk_predictions_BioTrainable_{s}.npz')) for s in seeds]
    y=primary[0]['label'];groups=primary[0]['group'];unique=np.unique(groups)
    rng=np.random.default_rng(303);draws=[]
    members=[np.flatnonzero(groups==g) for g in unique]
    for _ in range(500):draws.append(np.concatenate([members[j] for j in rng.integers(len(unique),size=len(unique))]))
    for other in ['BioFrozen','BioScrambled','UnstructuredSmall','LEARNED_spatial','MOMENT']:
        controls=[dict(np.load(out/f'risk_predictions_{other}_{s}.npz')) for s in seeds]
        def delta(indices):
            return np.mean([average_precision(y[indices],a['score'][indices,-1])-average_precision(y[indices],b['score'][indices,-1])
                            for a,b in zip(primary,controls)])
        estimate=delta(np.arange(len(y)));sample=np.array([delta(i) for i in draws])
        rows.append(dict(comparison='BioTrainable minus '+other,ap_difference=float(estimate),
                         lower=float(np.quantile(sample,.025)),upper=float(np.quantile(sample,.975)),groups=len(unique)))
    return rows


def risk_diagnostics(out):
    scenes=json.loads((out/'risk_scenes.json').read_text());rows=[]
    for path in sorted(out.glob('risk_predictions_*.npz')):
        state=np.load(path);score=state['score'];y=state['label'];threshold=float(state['threshold'])
        name=path.stem[len('risk_predictions_'):-3];seed=int(path.stem[-2:])
        selected=[scenes[i] for i in state['indices']]
        lead=[];detected=0
        for i,s in enumerate(selected):
            if not y[i]:continue
            times=np.arange(-score.shape[1]+1,1)/30
            advance=float(s['contact_seconds'])-times
            alarms=(score[i]>=threshold)&state['available'][i]&(advance>0)&(advance<=2)
            if alarms.any():detected+=1;lead.append(float(np.max(advance[alarms])))
        probability=score[:,-1];ece=0.
        for lower in np.arange(0,1,.1):
            take=(probability>=lower)&(probability<lower+.1 if lower<.9 else probability<=1)
            if take.any():ece+=take.mean()*abs(y[take].mean()-probability[take].mean())
        a=np.arctan2(state['direction'][:,1],state['direction'][:,0])
        b=np.arctan2(state['target_direction'][:,1],state['target_direction'][:,0])
        error=np.abs(np.arctan2(np.sin(a-b),np.cos(a-b)))*180/np.pi
        rows.append(dict(model=name,seed=seed,ece10=float(ece),
            warning_capture=detected/int(y.sum()),conditional_lead_median_s=float(np.median(lead)) if lead else '',
            positive_direction_mae_degrees=float(error[y>0].mean()),
            direction_head='neural_adapter' if name=='LEARNED_spatial' else 'joint_risk_head'))
    save_rows(out/'risk_diagnostics.csv',rows)
    return rows


def supplemental(neural,da,nrows,drows):
    efficiency=[]
    if (neural/'closed_loop_quarter/episodes.csv').exists():
        for r in read_rows(neural/'closed_loop_quarter/episodes.csv'):
            efficiency.append(dict(system='neural_BC',model=r['model'],seed=r['seed'],scene=r['scene'],
                training_scenes=30,success=r['success'],collision=r['collision'],timeout=r['timeout']))
        for r in nrows:
            if r['condition']=='clean' and r['model'] in ['BioTrainable','BioScrambled','UnstructuredSmall']:
                efficiency.append(dict(system='neural_BC',model=r['model'],seed=r['seed'],scene=r['scene'],
                    training_scenes=120,success=r['success'],collision=r['collision'],timeout=r['timeout']))
    for r in drows:
        if r['condition']=='clean' and r['arm'] in ['paired','quarter']:
            efficiency.append(dict(system='local_LTD',model='paired',seed=r['seed'],scene=r['scene'],
                training_scenes=30 if r['arm']=='quarter' else 120,success=r['success'],collision=r['collision'],timeout=r['timeout']))
    save_rows(da/'data_efficiency_episodes.csv',efficiency)
    # First observed success/collision/timeout cases, not selected for appearance.
    cases=[]
    for title,rows,source,key in [('Neural',nrows,neural/'closed_loop/trajectories','model'),('Local LTD',drows,da/'test','arm')]:
        for metric in ['success','collision','timeout']:
            r=next((r for r in rows if r['condition']=='clean' and float(r[metric])==1 and not r.get('trajectory_reused_from')),None)
            if r is None:continue
            if title=='Neural':
                scene=next(s for s in json.loads((neural/'closed_loop/scenes.json').read_text()) if s['seed']==int(r['scene']))
                log=json.loads((source/f'{r[key]}_{r["seed"]}_clean_{r["scene"]}.json').read_text())
            else:
                payload=json.loads((source/f'{r[key]}_{r["seed"]}_clean_{r["scene"]}.json').read_text());scene=payload['scene'];log=payload['trajectory']
            cases.append((title+' / '+metric+' / '+r[key],scene,log))
    fig,axes=plt.subplots(1,len(cases),figsize=(4*len(cases),4),squeeze=False)
    for ax,(title,scene,log) in zip(axes[0],cases):
        for center,radius,velocity in zip(scene['positions'],scene['radii'],scene['velocity']):
            ax.add_patch(plt.Circle(center,radius+.15,alpha=.2,color='red'))
            ax.arrow(*center,*np.asarray(velocity)*3,width=.015,color='red')
        ax.plot([r['x'] for r in log],[r['y'] for r in log],linewidth=1.5)
        ax.scatter(*scene['goal'],marker='*',s=90,color='green');ax.scatter(0,0,color='black',s=15)
        ax.set_aspect('equal');ax.set_xlim(-.5,5.6);ax.set_ylim(-2.2,2.2);ax.set_title(title,fontsize=8)
    fig.tight_layout();fig.savefig(da/'trajectory_cases.png',dpi=160);plt.close(fig)
    return efficiency


def generate(neural,da):
    nrows=read_rows(neural/'closed_loop/episodes.csv');drows=read_rows(da/'episodes.csv')
    nsummary=summarize(nrows,'model');dsummary=summarize(drows,'arm')
    save_rows(neural/'closed_loop/summary.csv',nsummary);save_rows(da/'summary.csv',dsummary)
    contrasts=[]
    for rows,key,primary,controls,directory in [
        (drows,'arm','paired',['frozen','time_shifted','MatchedGradient','LC4ScrambledReplay','MOMENTReplay'],da),
        (nrows,'model','BioTrainable',['BioFrozen','BioScrambled','UnstructuredSmall','LEARNED_spatial'],neural/'closed_loop')]:
        local=[]
        for condition in dict.fromkeys(r['condition'] for r in rows):
            chosen=[r for r in rows if r['condition']==condition]
            for control in controls:
                for metric in ['success','collision','stationary_s']:
                    local.append(dict(condition=condition,**paired_scene_interval(chosen,primary,control,metric,key)))
        save_rows(directory/'comparisons.csv',local);contrasts.extend(local)
    risks=read_rows(neural/'risk_metrics.csv');rcomp=risk_comparisons(neural)
    save_rows(neural/'risk_comparisons.csv',rcomp)
    risk_diagnostics(neural);efficiency=supplemental(neural,da,nrows,drows)
    condition=read_rows(da/'conditioning/results.csv');train=read_rows(da/'training.csv')
    condition_summary=[]
    for arm in dict.fromkeys(r['arm'] for r in condition):
        sub=[r for r in condition if r['arm']==arm]
        condition_summary.append(dict(arm=arm,selectivity=float(np.mean([float(r['selectivity']) for r in sub])),
            target_depression=float(np.mean([float(r['target_depression']) for r in sub])),
            control_depression=float(np.mean([float(r['control_depression']) for r in sub])),
            dose=float(np.mean([float(r['dose_left']) for r in sub]))))
    save_rows(da/'conditioning/summary.csv',condition_summary)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,summaries,title in [(axes[0],dsummary,'Local learning (clean)'),(axes[1],nsummary,'Neural BC (clean)')]:
        sub=[r for r in summaries if r['condition']=='clean'];x=np.arange(len(sub))
        ax.bar(x-.24,[r['success'] for r in sub],.24,label='Goal success')
        ax.bar(x,[r['collision'] for r in sub],.24,label='Collision')
        ax.bar(x+.24,[r['timeout'] for r in sub],.24,label='Timeout',color='gray')
        ax.set_xticks(x,[r['model'] for r in sub],rotation=65,ha='right',fontsize=7)
        ax.set_ylim(0,1);ax.set_title(title);ax.legend(fontsize=7)
    for seed in [41,42,43]:
        sub=[r for r in train if int(r['seed'])==seed]
        axes[2].plot([int(r['episode']) for r in sub],[float(r['saturated_fraction']) for r in sub],label=str(seed))
    axes[2].set_title('Plastic weights at lower bound');axes[2].set_xlabel('Training episodes');axes[2].legend()
    fig.tight_layout();fig.savefig(da/'performance.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    arms=[r['arm'] for r in condition_summary];x=np.arange(len(arms))
    axes[0].bar(x,[r['selectivity'] for r in condition_summary]);axes[0].set_xticks(x,arms,rotation=35,ha='right')
    axes[0].set_title('Image-conditioned readout selectivity')
    for model in ['BioTrainable','BioScrambled','UnstructuredSmall']:
        curve=read_rows(neural/'training_curves.csv')
        means=[np.mean([float(r['validation_loss']) for r in curve if r['model']==model and int(r['epoch'])==e]) for e in range(1,33)]
        axes[1].plot(range(1,33),means,label=model)
    axes[1].set_title('Risk validation BCE');axes[1].set_xlabel('Epoch');axes[1].legend()
    fig.tight_layout();fig.savefig(da/'conditioning_and_training.png',dpi=160);plt.close(fig)
    lines=['# FlyNav v0.3 首批正式训练与闭环结果','','2026-10-29。结果来自保存的实际训练、权重和轨迹；三训练种子不是三个生物个体。',
           '多巴胺记忆层为工程代用；真实连接组来源限于 LC4 K/DN。完整控制参数、剂量和来源见配置与执行记录。','',
           '## 多巴胺闭环（clean）','','| 模型/控制 | 到达 | 碰撞 | 超时 | 停车s | 平均速度 | p50均值ms |','|---|---:|---:|---:|---:|---:|---:|']
    for r in dsummary:
        if r['condition']=='clean':lines.append(f'| {r["model"]} | {r["success"]:.3f} | {r["collision"]:.3f} | {r["timeout"]:.3f} | {r["stationary_s"]:.2f} | {r["mean_speed"]:.3f} | {r["latency_p50_ms"]:.2f} |')
    lines+=['','## 神经行为克隆（clean）','','| 模型 | 到达 | 碰撞 | 超时 | 停车s | p50均值ms |','|---|---:|---:|---:|---:|---:|']
    for r in nsummary:
        if r['condition']=='clean':lines.append(f'| {r["model"]} | {r["success"]:.3f} | {r["collision"]:.3f} | {r["timeout"]:.3f} | {r["stationary_s"]:.2f} | {r["latency_p50_ms"]:.2f} |')
    lines+=['','Oracle 使用几何全状态，BC 使用教师动作，多巴胺只用接触反馈；三者的成绩是工程能力参照，不是同监督信息比较。',
            '同数据 MatchedGradient 共享 KC/动作支持与接触来源，但使用2秒回报及32轮重放，不能把差值纯归因为生物规则。','',
            '## 风险预训练（单视频 natural）','','| 模型 | AP种子均值 | AUROC | Brier | 整段负例任意报警 |','|---|---:|---:|---:|---:|']
    for name in dict.fromkeys(r['model'] for r in risks):
        sub=[r for r in risks if r['model']==name]
        mean=lambda k:np.mean([float(r[k]) for r in sub])
        lines.append(f'| {name} | {mean("ap"):.4f} | {mean("auroc"):.4f} | {mean("brier"):.4f} | {mean("episode_false_alarm"):.3f} |')
    lines+=['','matched历史AP不能与本表直接当增益比较。LEARNED_spatial保留原模型/目标，输入和求解器预算不同；主人工预算比较为UnstructuredSmall。','',
            '## 主要配对区间','','| 比较 | 指标差 | 95%描述区间 |','|---|---:|---|']
    for r in contrasts:
        if r['condition']=='clean' and r['metric'] in ['success','collision']:
            lines.append(f'| {r["arm_a"]} − {r["arm_b"]} / {r["metric"]} | {r["mean_difference"]:+.3f} | [{r["lower"]:+.3f}, {r["upper"]:+.3f}] |')
    lines+=['','三种子先在基础场景内平均，500次按独立场景配对bootstrap；clean为30场景，OOD每条件6个同源场景，区间是描述性而非多重性校正。',
            '权重相同的 frozen/no-DA/no-eligibility 复用确定性轨迹，episodes.csv明确标记；复用不增加独立样本数。','',
            '## 图像条件化','','| 控制 | 目标读出下降 | 其他线索下降 | 选择性差 | 剂量 |','|---|---:|---:|---:|---:|']
    for r in condition_summary:lines.append(f'| {r["arm"]} | {r["target_depression"]:.4f} | {r["control_depression"]:.4f} | {r["selectivity"]:.4f} | {r["dose"]:.2f} |')
    lines+=['','## 数据效率','','| 系统/模型 | 训练场景 | 到达 | 碰撞 |','|---|---:|---:|---:|']
    for system,model in dict.fromkeys((r['system'],r['model']) for r in efficiency):
        for count in [30,120]:
            sub=[r for r in efficiency if r['system']==system and r['model']==model and r['training_scenes']==count]
            if sub:lines.append(f'| {system}/{model} | {count} | {np.mean([float(r["success"]) for r in sub]):.3f} | {np.mean([float(r["collision"]) for r in sub]):.3f} |')
    lines+=['','神经BC两组匹配优化步数，但都继承相同风险预训练；多巴胺组是实际30与120次在线接触经历，交互步数不相等。不能合并为同预算数据效率曲线。','',
            '## OOD到达率','','| 模型 | clean同6场景 | low_texture | occlusion | noise | fast | frame_drop |','|---|---:|---:|---:|---:|---:|---:|']
    for summaries,names in [(dsummary,['paired','frozen','MatchedGradient']),(nsummary,['BioTrainable','BioFrozen','BioScrambled','UnstructuredSmall','LEARNED_spatial','Oracle'])]:
        for name in names:
            source=drows if summaries is dsummary else nrows
            key='arm' if summaries is dsummary else 'model'
            clean=[r for r in source if r[key]==name and r['condition']=='clean']
            ids=sorted({int(r['scene']) for r in clean})[:6]
            values=[float(np.mean([float(r['success']) for r in clean if int(r['scene']) in ids]))]
            values += [next(r['success'] for r in summaries if r['model']==name and r['condition']==c) for c in ['low_texture','occlusion','noise','fast','frame_drop']]
            lines.append('| '+name+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines+=['','OOD与同源6个clean场景比较；局部学习在这6个clean场景也到达0，存在地板效应，不能从30场景总体值推断其OOD损失。',
            '![任务表现与饱和](performance.png)','![条件化与风险训练](conditioning_and_training.png)','![首个成功碰撞停滞案例](trajectory_cases.png)','',
            '## 限制与完整文件','','OOD、数据效率、代价、预警和失败例见补充分析与各CSV。路径效率使用直线下界，未计算标准SPL。',
            '时延为图像数组到输出，包含共享前端与推理，排除渲染/初始化/通信；CPU单线程作业并行运行，数值受共享主机负载影响。',
            '合成球体视觉、有限二维场景、固定目标先验、小位移LK以及尚未整段校准的风险警报限制泛化。',
            '本批没有真实KC/PPL101/MBON11子图、真实机器人或全脑动力学证据，不将行为收益归结为两枚真实多巴胺细胞。','']
    (da/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    (neural/'report.md').write_text('# FlyNav v0.3 神经网络正式批\n\n完整联合报告见 `../'+da.name+'/report.md`。本目录保存实际风险/策略训练曲线、全部检查点与闭环轨迹。\n',encoding='utf-8')
    dump(da/'counts.json',dict(neural_episodes=len(nrows),dopamine_episode_rows=len(drows),
        dopamine_actual_trajectories=len(list((da/'test').glob('*.json')))-1,
        neural_checkpoints=len(list((neural/'models').glob('*.pt')))))
    print('Reports and figures generated from saved results.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--neural',required=True);p.add_argument('--dopamine',required=True)
    a=p.parse_args();generate(ROOT/a.neural,ROOT/a.dopamine)
