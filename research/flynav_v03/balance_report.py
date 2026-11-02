"""Fresh-scene paired evaluation of the startup-balanced readout continuation."""
import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.flynav_v03.features import ROOT
from research.flynav_v03.report import read_rows,summarize
from research.flynav_v03.formal import save_rows,dump
from research.flynav_v03.statistics import paired_scene_interval


def deployment_cost(out,source):
    rows=[];original=read_rows(source/'complexity.csv')
    for name in ['BioTrainable','BioFrozen','BioScrambled','UnstructuredSmall','LEARNED_spatial','MOMENT']:
        values=[r for r in original if r['model']==name];r=values[0]
        risk=int(r['risk_trainable']);policy=int(r['trainable'])-1987
        rows.append(dict(model=name,offline_risk_parameters=183 if name=='LEARNED_spatial' else risk,
            control_risk_adapter_parameters=risk,policy_active_learned_parameters=policy,
            deployed_active_learned_parameters=risk+policy,stored_single_checkpoint_trainable=int(r['trainable']),
            loaded_parameter_elements_both_networks=2*(int(r['trainable'])+int(r['frozen_parameters'])),
            active_definition='parameters_affecting_reported_risk_and_action_outputs',
            continuation_trainable=4361,policy_input_dimension=126,fixed_buffer_elements_per_checkpoint=int(r['fixed_buffer_elements']),
            neural_risk_feature_rank_min=min(int(x['effective_rank']) for x in values),
            neural_risk_feature_rank_max=max(int(x['effective_rank']) for x in values)))
    save_rows(out/'deployment_complexity.csv',rows)
    lines=['','## 实际部署参数口径','','| 模型 | 离线风险参数 | 控制风险头/分支 | 动作头/分支 | 双分支活跃学习参数 | 单检查点登记参数 |','|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f'| {r["model"]} | {r["offline_risk_parameters"]} | {r["control_risk_adapter_parameters"]} | {r["policy_active_learned_parameters"]} | {r["deployed_active_learned_parameters"]} | {r["stored_single_checkpoint_trainable"]} |')
    lines+=['','风险与策略使用分别冻结/训练的分支版本。活跃参数指影响最终风险/动作的学习参数；当前代码还加载并计算未使用任务头，BioTrainable两完整模块共14252个参数元素（另有固定buffer），不能把7904当作总存储/执行规模。固定buffer含身份元数据，前端局部池另计；当前共享前端未裁剪。LEARNED_spatial的原183参数离线模型与控制适配器分开。当前实现没有BIO计算成本优势。','']
    return lines


def generate(out,source):
    rows=read_rows(out/'closed_loop/episodes.csv');summary=summarize(rows,'model')
    save_rows(out/'summary.csv',summary);clean=[r for r in rows if r['condition']=='clean']
    names=['BioTrainable','BioFrozen','BioScrambled','UnstructuredSmall','LEARNED_spatial','MOMENT']
    comparisons=[]
    for name in names:
        for metric in ['success','collision','timeout','stationary_s']:
            comparisons.append(paired_scene_interval(clean,name,'Parent_'+name,metric))
    for other in names[1:]:
        for metric in ['success','collision']:
            comparisons.append(paired_scene_interval(clean,'BioTrainable',other,metric))
    goal=read_rows(out/'goal_only.csv') if (out/'goal_only.csv').exists() else []
    if goal:
        for metric in ['success','collision']:
            comparisons.append(paired_scene_interval(clean+goal,'BioTrainable','GoalOnly',metric))
    save_rows(out/'comparisons.csv',comparisons)
    risks=read_rows(source/'risk_metrics.csv');validation=read_rows(out/'validation.csv')
    latency=read_rows(out/'isolated_latency.csv')
    lines=['# FlyNav v0.3 启动平衡续训：新留出场景结果','','2026-10-29。冻结视觉分支，仅用同一教师数据续训动作头32轮；6候选×3种子。',
        '测试使用全新333029–333058基础场景，Parent为相同新场景上的续训前模型。风险预训练指标来自原批，未重新拟合。','',
        '## 联合任务指标','','| 模型 | 到达 | 碰撞 | 超时 | 停车秒 | Parent到达 | Parent碰撞 | 风险AP(原冻结头) |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in names:
        s=next(r for r in summary if r['model']==name and r['condition']=='clean')
        parent=next(r for r in summary if r['model']=='Parent_'+name and r['condition']=='clean')
        ap=np.mean([float(r['ap']) for r in risks if r['model']==name])
        lines.append(f'| {name} | {s["success"]:.3f} | {s["collision"]:.3f} | {s["timeout"]:.3f} | {s["stationary_s"]:.2f} | {parent["success"]:.3f} | {parent["collision"]:.3f} | {ap:.4f} |')
    oracle=next(r for r in summary if r['model']=='Oracle' and r['condition']=='clean')
    lines+=['',f'完整几何教师参照：到达{oracle["success"]:.3f}、碰撞{oracle["collision"]:.3f}、超时{oracle["timeout"]:.3f}。信息不等同视觉学生，不能当同监督算法优势。',
        '每模型三种子、90个episode行来自30个独立基础场景。低碰撞若伴随永久停车/超时，不算避障成功。',
        '启动修复会让更多机器人实际运动，因此必须同时看碰撞；到达增加不能直接解释成安全性提高。','',
        '## 场景配对区间','','| 比较 | 指标 | 差 | 95%描述区间 |','|---|---|---:|---|']
    if goal:
        lines.insert(lines.index('## 场景配对区间')-1,
            f'事后GoalOnly诊断（相同30场景、一次确定性运行，无训练）：到达{np.mean([float(r["success"]) for r in goal]):.3f}、碰撞{np.mean([float(r["collision"]) for r in goal]):.3f}。它检查是否只在可直行场景到达，不用于选参数。')
    for r in comparisons:
        if r['metric'] in ['success','collision']:
            lines.append(f'| {r["arm_a"]} − {r["arm_b"]} | {r["metric"]} | {r["mean_difference"]:+.3f} | [{r["lower"]:+.3f}, {r["upper"]:+.3f}] |')
    lines+=['','三种子先在场景内平均，500次基础场景配对bootstrap；条件于这批训练、参数与场景，不是跨标本/真实机器人不确定性。','',
        '## OOD（同源6场景）','','| 模型 | clean | 低纹理 | 遮挡 | 噪声 | 快速障碍 | 丢帧 |','|---|---:|---:|---:|---:|---:|---:|']
    for name in names:
        sub=[r for r in clean if r['model']==name];ids=sorted({int(r['scene']) for r in sub})[:6]
        values=[np.mean([float(r['success']) for r in sub if int(r['scene']) in ids])]
        values.extend(next(r['success'] for r in summary if r['model']==name and r['condition']==c) for c in ['low_texture','occlusion','noise','fast','frame_drop'])
        lines.append('| '+name+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines+=['','每OOD条件6个基础场景，变体不是新独立样本；完整碰撞、超时、覆盖与轨迹见CSV。','',
        '## 校验与成本','','| 模型 | 验证启动准确率 | 验证整体准确率 | p50 ms | p95 ms |','|---|---:|---:|---:|---:|']
    for name in names:
        v=[r for r in validation if r['model']==name];t=next(r for r in latency if r['model']==name)
        lines.append(f'| {name} | {np.mean([float(r["startup_accuracy"]) for r in v]):.3f} | {np.mean([float(r["validation_accuracy"]) for r in v]):.3f} | {float(t["p50_ms"]):.2f} | {float(t["p95_ms"]):.2f} |')
    lines+=['','续训可变参数均为4,361个动作头系数；视觉/结构分支冻结，参数总量和原输入不变。',
        '时延在所有并行闭环作业结束后，以第一种子和预定前2个clean场景单进程回放，汇合帧p50/p95；包含图像编码与输出，排除渲染、初始化和通信。回放不增加任务样本。',
        '没有加入目标先验、安全层或外部控制覆盖；动作来自训练后的同一网络。','',
        '## 关键边界','','本批使用额外32轮动作头训练；Parent没有额外优化，因此配对差是整个续训方案的效果，尚未隔离额外训练和样本重权的单独贡献。不能用新旧不同场景的总体率替代Parent配对。',
        'LPLC2和KC记忆是工程/生物启发；真实结构限于LC4。控制结果不证明真实布线独特性。',
        '原正式批的风险、局部多巴胺和未修复BC结果全部保留，联合报告见原结果目录。进一步判断见本目录interpretation.md。','']
    lines+=deployment_cost(out,source)
    lines+=['','![到达碰撞超时](task_metrics.png)','![同场景父模型与续训轨迹](paired_trajectories.png)',
            '轨迹图红圈为初始障碍膨胀半径；红箭头为障碍截至Balanced episode结束的位移。动态障碍可能离开初始圆，不能仅据初始圆与路径交叉判碰撞。','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(10,4));x=np.arange(len(names));width=.23
    for offset,key,label in [(-width,'success','Goal success'),(0,'collision','Collision'),(width,'timeout','Timeout')]:
        ax.bar(x+offset,[next(r[key] for r in summary if r['model']==name and r['condition']=='clean') for name in names],width,label=label)
    ax.set_xticks(x,names,rotation=20,ha='right');ax.set_ylim(0,1);ax.legend();fig.tight_layout()
    fig.savefig(out/'task_metrics.png',dpi=160);plt.close(fig)
    # First observed improvement and first collision for the primary model/seed.
    selected=[]
    primary=[r for r in clean if r['model']=='BioTrainable' and int(r['seed'])==41]
    for outcome in ['success','collision']:
        row=next((r for r in primary if int(r[outcome])==1),None)
        if row is not None:selected.append((outcome,row))
    if selected:
        fig,axes=plt.subplots(1,len(selected),figsize=(5*len(selected),4),squeeze=False)
        scenes={s['seed']:s for s in json.loads((out/'closed_loop/scenes.json').read_text())}
        for ax,(outcome,row) in zip(axes[0],selected):
            scene=scenes[int(row['scene'])]
            for p,r in zip(scene['positions'],scene['radii']):ax.add_patch(plt.Circle(p,r+.15,color='red',alpha=.2))
            for name,label in [('Parent_BioTrainable','Parent'),('BioTrainable','Balanced')]:
                log=json.loads((out/'closed_loop/trajectories'/f'{name}_41_clean_{row["scene"]}.json').read_text())
                ax.plot([r['x'] for r in log],[r['y'] for r in log],label=label)
            duration=log[-1]['t']
            for position,velocity in zip(scene['positions'],scene['velocity']):
                if np.linalg.norm(velocity)>0:
                    displacement=np.asarray(velocity)*duration
                    ax.arrow(position[0],position[1],displacement[0],displacement[1],width=.015,color='red')
            ax.scatter(*scene['goal'],marker='*',s=100,color='green');ax.set_aspect('equal');ax.legend();ax.set_title(outcome+' / '+row['scene']+' (initial circles)')
        fig.tight_layout();fig.savefig(out/'paired_trajectories.png',dpi=160);plt.close(fig)
    dump(out/'counts.json',dict(episode_rows=len(rows),policy_checkpoints=len(list((out/'models').glob('*_policy.pt'))),
        new_optimized_heads=18,parent_copies=18,independent_test_scenes=30))
    print('Fresh-scene balanced report written.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--source',required=True);a=p.parse_args()
    generate(ROOT/a.out,ROOT/a.source)
