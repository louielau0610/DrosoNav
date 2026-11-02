"""Report the completed P1-S against its reused P1 reference records."""
import csv
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
NEURAL=['ours_neural_v9','ours_neural_shuffled_101','ours_neural_shuffled_202',
        'ours_neural_shuffled_303','ours_neural_none']
PROFILES=NEURAL+['dwa_local','simple']

def main():
    base=ROOT/'results/nav_structure_v1'
    p1=json.loads((base/'p1_complete_20261026/summary.json').read_text())
    folder=base/'p1s_maps_20261026'
    new=json.loads((folder/'summary.json').read_text())
    manifest=json.loads((ROOT/'profiles/experiments/nav_structure_v1/p1_s_maps.json').read_text())
    task_ids={t['task_id'] for t in manifest['tasks']}
    rows=[dict(r,source_results='p1_complete_20261026') for r in p1 if r['task_id'] in task_ids]
    rows += [dict(r,source_results='p1s_maps_20261026') for r in new]
    assert len(new)==36 and all(r['trial_valid'] for r in new)
    index={(r['task_id'],r['profile']):r for r in rows}
    assert len(rows)==len(index)==63
    out=base/'p1s_complete_20261026';out.mkdir(exist_ok=False)
    summary={};deltas={}
    for profile in PROFILES:
        summary[profile]={}
        for scene in ('M0','M1','M3'):
            group=[r for r in rows if r['profile']==profile and r['task_id'].startswith(scene+'_')]
            assert len(group)==3
            summary[profile][scene]=dict(n=3,successes=sum(r['success'] for r in group),
                collision_tasks=sum(r['collision'] for r in group),mean_time_cost_s=statistics.mean(r['time_cost'] for r in group))
        if profile in NEURAL[1:]:
            deltas[profile]=[index[(f'M3_Q{q}_normal',profile)]['time_cost']-
                            index[(f'M3_Q{q}_normal','ours_neural_v9')]['time_cost'] for q in range(3)]
    decision=dict(next_stage='stop_structure_expansion',p2_started=False,p3_started=False,p4_started=False,
                  reason='All five neural configurations retain 3/3 collision-free M3 arrivals. Matched no-recurrence mean time differs by 0.460 s; shuffled means differ by 0.540-1.228 s. The small screen does not provide a clear structure contribution cue for the 480-trial expansion. Preserve small timing differences as exploratory, not an equivalence claim.',
                  scope='Matched graph/readout schemes; no-recurrence retains anatomical input, neuron dynamics and peripheral mechanisms.')
    for name,value in [('selected_comparison',rows),('summary',summary),('m3_paired_differences_s',deltas),('decision',decision)]:
        (out/(name+'.json')).write_text(json.dumps(value,indent=2),encoding='utf-8')
    with (out/'condition_matrix.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        fields=['task_id']+[p+'_'+k for p in PROFILES for k in ('success','time_cost_s')]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for task_id in sorted(task_ids):
            record=dict(task_id=task_id)
            for profile in PROFILES:
                r=index[task_id,profile]
                record[profile+'_success']=r['success'];record[profile+'_time_cost_s']=r['time_cost']
            writer.writerow(record)
    lines=['# P1-S 结构初筛','',
           '2026-10-26。追加 36 次任务全部有效、无碰撞到达；复用 P1 原图、DWA、simple 的同任务记录。所选条件为 M0、M1、M3，各三个实例。','',
           '| 配置 | M0 成功/3（平均时间代价） | M1 | M3 |','|---|---|---|---|']
    for profile in PROFILES:
        cells=[f"{summary[profile][scene]['successes']}/3 ({summary[profile][scene]['mean_time_cost_s']:.3f} s)" for scene in ('M0','M1','M3')]
        lines.append('| '+profile+' | '+' | '.join(cells)+' |')
    lines += ['', '原图在 M3 的均值为 33.480 秒，三个打乱配置为 34.357、34.020、34.708 秒，无递归为 33.940 秒。原图相对部分配置有小幅时间优势，但三个实例不足以把它解释为稳健结构贡献；匹配读出的无递归配置完整保留到达收益。', '',
              '当前证据支持：现有神经控制方案在这些 U 形任务中优于本轮 DWA 和 simple。当前证据尚不足以把收益归因于真实连线组织或被测运行传播。无递归仍保留解剖输入映射、神经元自身动态、方向/路径积分机制及匹配冻结读出；本轮也没有把结构和读出适配完全隔离。', '',
              '按实验方案第 9.4 节，五种神经配置接近时先研究共同编码、读出和外围控制。本轮不启动 480 次 P2，也不实现 P3 局部连接掩码或 P4 紧凑结构。保留小幅时间差作为探索结果，不把未见清楚差异写成性能等价证明。', '',
              '累计完成 72 次 P1＋36 次 P1-S＝108 次研究任务，另有 P0 的两次接入和 12 次开发任务。基础设施失败、输入协议排除和主动中断均在执行记录及原始来源中保留。','',
              '![M3 三任务配对时间差](m3_paired_time_differences.png)']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4.5),constrained_layout=True)
    for offset,(profile,values) in enumerate(deltas.items()):
        ax.scatter([q+(offset-1.5)*.035 for q in range(3)],values,label=profile,s=45)
    ax.axhline(0,color='.4',linestyle='--',linewidth=1)
    ax.set(xticks=[0,1,2],xticklabels=['Q0','Q1','Q2'],ylabel='time cost minus original (s)',
           title='M3: paired completion-time differences (3 task instances)')
    ax.grid(alpha=.2);ax.legend(fontsize=8,loc='upper right')
    fig.savefig(out/'m3_paired_time_differences.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2));print('Recorded decision:',decision['next_stage']);print(out)

if __name__=='__main__':main()
