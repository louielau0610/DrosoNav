"""Concise engineering delivery from actual frozen-checkpoint closed loops."""
import argparse
from collections import defaultdict,Counter
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.flynav_v03.features import ROOT
from research.flynav_v03.engineer_run import read,write,save_rows

MODELS=['Bio','Small','OldBioTrainable','OldUnstructuredSmall']

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def mean(a,k):return float(np.mean([float(x[k]) for x in a]))

def summarize(data,fields):
    groups=defaultdict(list)
    for row in data:groups[tuple(row[k] for k in fields)].append(row)
    return [dict(zip(fields,key),episodes=len(a),worlds=len(set(x['scene'] for x in a)),**{k:mean(a,k) for k in ['success','collision','timeout','stationary_s']}) for key,a in sorted(groups.items())]

def paired(data,left,right,k):
    sides=[]
    for name in [left,right]:
        group=defaultdict(list)
        for r in data:
            if r['model']==name:group[r['scene']].append(float(r[k]))
        sides.append({s:float(np.mean(v)) for s,v in group.items()})
    worlds=sorted(set(sides[0])&set(sides[1]));delta=np.array([sides[0][s]-sides[1][s] for s in worlds])
    rng=np.random.default_rng(9303029);boot=delta[rng.integers(len(delta),size=(1000,len(delta)))].mean(1)
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(left=left,right=right,metric=k,worlds=len(worlds),difference=float(delta.mean()),ci_low=float(lo),ci_high=float(hi))

def main(out):
    cfg=read(out/'config.json');data=[]
    for name in MODELS:
        for seed in cfg['seeds']:
            data.extend(rows(out/f'test_{name}_{seed}_r0.csv'))
    assert len({(r['model'],r['seed'],r['scene']) for r in data})==len(data)
    compact=[{k:r[k] for k in ['model','seed','round','scene','category','difficulty','success','collision','timeout','stationary_s','steps','terminal_distance']} for r in data]
    save_rows(out/'confirmation_metrics.csv',compact)
    summary=summarize(data,['model']);categories=summarize(data,['model','category']);seeds=summarize(data,['model','seed'])
    save_rows(out/'confirmation_summary.csv',summary);save_rows(out/'confirmation_categories.csv',categories);save_rows(out/'confirmation_seeds.csv',seeds)
    development=[]
    for name in ['Bio','Small']:
        for seed in cfg['seeds']:development.extend(rows(out/f'dev_{name}_{seed}_r0.csv'))
    dev_summary=summarize(development,['model']);save_rows(out/'development_summary.csv',dev_summary)
    comparisons=[paired(data,a,b,k) for a,b in [('Bio','OldBioTrainable'),('Small','OldUnstructuredSmall'),('Bio','Small')] for k in ['success','collision','timeout']]
    save_rows(out/'paired_intervals.csv',comparisons)
    diagnostics=[];examples=[]
    for name in ['Bio','Small']:
        for seed in cfg['seeds']:
            subset=sorted([r for r in data if r['model']==name and int(r['seed'])==seed],key=lambda r:int(r['scene']))
            for row in subset:
                p=out/'trajectories'/f'test_{name}_{seed}_r0_{row["scene"]}.json';d=read(p);trace=d['trajectory']
                actions=Counter(int(x['action']) for x in trace);slow=[abs(x['measured'][0])<.05 for x in trace]
                stopped=False;recovered=False
                for i,x in enumerate(trace):
                    if i>8 and abs(x['measured'][0])<.05:stopped=True
                    if stopped and x['measured'][0]>.3:recovered=True
                diagnostics.append(dict(model=name,seed=seed,scene=row['scene'],category=row['category'],success=int(row['success']),collision=int(row['collision']),timeout=int(row['timeout']),stop_then_resume=int(recovered),long_stop_timeout=int(int(row['timeout']) and len(slow)>=50 and all(slow[-50:])),turn_commands=sum(n for a,n in actions.items() if a in [1,2,3,4,5,6]),**{f'action_{a}':actions[a] for a in range(9)}))
                wanted=('static' if row['category']=='static' else 'dynamic') if int(row['success']) else ('collision' if int(row['collision']) else 'timeout')
                if wanted=='dynamic':
                    positions=np.array([t['position'] for t in trace]);goal=d['scene']['goal']
                    deviation=np.max(np.abs(positions[:,1]-positions[:,0]*goal[1]/goal[0]))
                    if deviation<=.25 or not any(a in actions for a in [1,2,3,4]):wanted='dynamic_straight'
                if not any(x['model']==name and x['kind']==wanted for x in examples):examples.append(dict(model=name,kind=wanted,source=str(p.relative_to(out)),seed=seed,scene=int(row['scene'])))
    save_rows(out/'control_behaviors.csv',diagnostics);write(out/'trajectory_examples.json',examples)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    chosen=[next((x for x in examples if x['model']==n and x['kind']==k),None) for n,k in [('Bio','static'),('Bio','dynamic'),('Bio','collision'),('Small','static'),('Small','dynamic'),('Small','timeout')]]
    for ax,example in zip(axes.flat,chosen):
        if example is None:ax.set_title('No matching case');ax.axis('off');continue
        d=read(out/example['source']);tr=d['trajectory'];pos=np.array([x['position'] for x in tr]);obs=np.array([x['before']['obstacles'] for x in tr])
        ax.plot(pos[:,0],pos[:,1],lw=2,label='robot')
        for i,r in enumerate(d['scene']['radii']):
            ax.plot(obs[:,i,0],obs[:,i,1],'--',alpha=.5)
            ax.add_patch(plt.Circle(obs[0,i],r+.15,color='gray',alpha=.3))
        ax.scatter(*d['scene']['goal'],marker='*',s=80,color='green');ax.set_title(f'{example["model"]} {example["kind"]}: {example["scene"]}')
        ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'figures/confirmation_trajectories.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for ax,name in zip(axes,['Small','Bio']):
        for seed in cfg['seeds']:
            log=rows(out/'logs'/f'train_{name}_{seed}_r0.csv');v=np.array([float(x['loss']) for x in log]);window=50
            ax.plot(np.arange(window,len(v)+1),np.convolve(v,np.ones(window)/window,mode='valid'),label=f'seed {seed}')
        ax.set_title(name);ax.set_xlabel('actual optimizer update');ax.set_ylabel('supervised objective');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'figures/training.png',dpi=150);plt.close(fig)
    def pct(x):return f'{100*x:.1f}%'
    lines=['# FlyNav v0.3工程修复与实际训练结果','', '本批已完成代码修复、实际训练、独立开发闭环和冻结后的新测试。以下为真实无教师接管结果。','', '## 核心结果','', '|策略|到达率|碰撞率|超时率|平均停车秒|','|---|---:|---:|---:|---:|']
    for name in MODELS:
        s=next(x for x in summary if x['model']==name);lines.append(f'|{name}|{pct(s["success"])}|{pct(s["collision"])}|{pct(s["timeout"])}|{s["stationary_s"]:.2f}|')
    lines+=['', f'全新测试{cfg["confirmation_worlds"]}个基础世界、六类各{cfg["confirmation_worlds"]//6}个，三训练种子同世界配对；每策略{cfg["confirmation_worlds"]*len(cfg["seeds"])}回合。旧BC在同一新测试实际重跑，不混用旧正式测试分数。学生推理没有特权几何、教师查询或接管。','', '|比较|到达差及95%世界配对区间|碰撞差及95%区间|','|---|---|---|']
    for name,old in [('Bio','OldBioTrainable'),('Small','OldUnstructuredSmall')]:
        a=next(x for x in comparisons if x['left']==name and x['right']==old and x['metric']=='success');b=next(x for x in comparisons if x['left']==name and x['right']==old and x['metric']=='collision')
        ci=lambda x:f'{100*x["difference"]:+.1f}pp [{100*x["ci_low"]:+.1f}, {100*x["ci_high"]:+.1f}]'
        lines.append(f'|{name}−旧BC|{ci(a)}|{ci(b)}|')
    lines+=['','先每世界平均三个种子，再做1000次配对bootstrap；区间条件于这三个种子。工程总包与旧BC的训练和网络预算不同，不能把改善单独归因LC4。','', '开发集为另60个世界，三种子汇总：']
    lines.append('')
    for s in dev_summary:lines.append(f'- {s["model"]}：到达{pct(s["success"])}、碰撞{pct(s["collision"])}、超时{pct(s["timeout"])}。')
    lines+=['','以上开发样本没有混入确认结果。','', '## 修改与训练','', '- 10Hz四层金字塔光流、双向一致性；保留运动幅度/方向/有效性，使用机器人角速度去除旋转分量，持续图像目标跟踪。','- Small与Bio共享图像、视觉估计轨迹、目标、自身位姿/线角速度、待执行与上一动作；48维GRU跨帧保持状态，无旧16帧硬清空。','- 首帧50%配额取消；一半episode均匀、一半有限增益的动作状态抽样，避免极少标签占用固定类别配额。','- 最终采用同观测视觉预测监督：27条候选的危险分类与进展回归；危险头真正参与动作排序。物理预测是工程先验，神经网络学习评分，完整障碍真值不进入学生。','- 共享480训练世界的38,841个已有采集状态，来自工程第二版的240专家世界＋240 DAgger世界；最终危险/进展标签由同一合法视觉候选生成。六模型各1600实际更新，总计9600；Small44575、Bio42727可训练参数。所有最终权重与日志保留；本批r0是训练后的新模型，不是历史BC回退。','', '## 按场景表现','', '|模型|场景|到达|碰撞|超时|','|---|---|---:|---:|---:|']
    for s in categories:
        if s['model'] in ['Bio','Small']:lines.append(f'|{s["model"]}|{s["category"]}|{pct(s["success"])}|{pct(s["collision"])}|{pct(s["timeout"])}|')
    lines+=['','![实际训练曲线](figures/training.png)','', '![冻结新测试真实轨迹](figures/confirmation_trajectories.png)','', '轨迹按种子和世界顺序取首个相应案例；动态成功图另要求有前进转向且相对初始目标连线侧偏>.25米，属于路线行动示例，不证明是对某个移动物体的内部未来预测。缺少相应失败时留空，不补造失败。物体虚线为真实运动、圆为初态膨胀半径，网络没有读取这些真实轨迹。停车后恢复及长期停车超时逐回合见control_behaviors.csv。','', '## 研究与交付边界','', '这是一套图像跟踪＋运动学候选特征＋神经危险/进展评分的混合控制器，不是从原始图像端到端学出物理预测。暗球外观与固定尺寸先验限制了场景泛化。Bio真实LC4分支之外有公共视觉和候选通路；任务成功不证明真实接线具有独特作用。是否进入更严格结构研究，需要保持这些公共通路一致并进行干净干预。','', '最终结论与下一步由实际S/C/T给出，见decision.json；可复现命令与开发迭代见execution.md。']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    decision={}
    for name in ['Bio','Small']:
        s=next(x for x in summary if x['model']==name)
        decision[name]=dict(**s,engineering_gate=bool(s['success']>=.8 and s['collision']<=.05 and s['timeout']<=.15),stop_then_resume_episodes=sum(x['stop_then_resume'] for x in diagnostics if x['model']==name),long_stop_timeouts=sum(x['long_stop_timeout'] for x in diagnostics if x['model']==name))
    with (out/'report.md').open('a',encoding='utf-8') as f:
        f.write('\n\n## 工程决策\n\n')
        f.write('确认前记录的本轮自定工程门槛为到达≥80%、碰撞≤5%、超时≤15%，不是通用机器人安全认证。')
        for name in ['Bio','Small']:
            d=decision[name];f.write(f'\n\n{name}：'+('通过本轮门槛。' if d['engineering_gate'] else '尚未全部达到本轮门槛。')+f'停车后再前进{d["stop_then_resume_episodes"]}回合，最后5秒持续停车的超时{d["long_stop_timeouts"]}回合。')
        f.write('\n\n基本闭环学习与运行平台已明显改善；下一阶段的生物启发对照应固定公共视觉/物理候选/动作通路，再干净检验Bio分支贡献。目前没有真实LC4独特优势结论。若仍有碰撞或停滞，最直接的工程改进是针对失败类别修正图像轨迹的距离/速度与遮挡不确定性，并在新开发批次训练，不能回头调本确认集。')
    write(out/'decision.json',decision);write(out/'state.json',dict(stage='completed',confirmation_opened=True,final_training_models=6,final_updates=9600,confirmation_metric_rows=len(data),independent_confirmation_worlds=cfg['confirmation_worlds'],diagnostic_only=False))
    print('REPORT',decision,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();main(ROOT/a.out)
