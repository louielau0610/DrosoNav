"""Render saved v0.2 results and write the research report without rerunning models."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from research.flynav_v01.v02_benchmark import MAIN,MODELS,ABLATIONS,save_json,ROOT
from research.flynav_v01.collision_test import save_csv,average_precision
from research.flynav_v01.lplc2_v02 import LocalOpponent
from research.flynav_v01.v02_scenes import frames


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def number(row,key):
    return float(row[key]) if row[key] not in ('','None') else np.nan


def run(output):
    config=json.loads((output/'v02_config.json').read_text(encoding='utf-8'))
    video=json.loads((output/'video_config.json').read_text(encoding='utf-8'))
    metrics=read_csv(output/'metrics.csv');comparisons=read_csv(output/'comparisons.csv')
    latency=read_csv(output/'latency.csv');cost=read_csv(output/'complexity.csv')
    availability=read_csv(output/'availability.csv');warnings=read_csv(output/'warning.csv')
    predictions=read_csv(output/'predictions.csv')
    scenes=json.loads((output/'scenes.json').read_text(encoding='utf-8'))

    def selected(view,model,condition='ALL'):
        return [r for r in metrics if r['view']==view and r['model']==model and r['condition']==condition]

    def value(view,model,key='ap',condition='ALL'):
        return float(np.nanmean([number(r,key) for r in selected(view,model,condition)]))

    def comp(a,b,view='matched'):
        return next(r for r in comparisons if r['view']==view and r['comparison']==a+' minus '+b)

    def comparison_text(a,b):
        r=comp(a,b)
        text=f"AP差 {number(r,'ap_difference'):+.4f}，95%区间 [{number(r,'lower95'):+.4f}, {number(r,'upper95'):+.4f}]"
        if (a,b) in [('L2','L0'),('L2','LEARNED-spatial'),('LC4+L2','L2'),('L2','MASK-only')]:
            text+=f"，四主比较参照区间 [{number(r,'lower98_75'):+.4f}, {number(r,'upper98_75'):+.4f}]"
        else:text+='（次要比较，未作多重性控制）'
        return text

    summary=[]
    for view in ['natural','matched','perturbed','old_reference']:
        for model in MODELS:
            rows=selected(view,model)
            summary.append(dict(view=view,model=model,ap_mean=value(view,model),
                ap_seed_sd=float(np.std([number(r,'ap') for r in rows],ddof=1)),
                auroc_mean=value(view,model,'auroc'),recall_mean=value(view,model,'recall'),
                fpr_mean=value(view,model,'fpr'),coverage_mean=value(view,model,'coverage')))
    save_csv(output/'summary.csv',summary)
    best=max(MAIN,key=lambda m:value('matched',m))
    best_all=max(MODELS,key=lambda m:value('matched',m))
    helpful=sorted(config['conditions'],key=lambda c:value('matched','L2',condition=c)-value('matched','L0',condition=c),reverse=True)
    # Quantify the intended matching rather than assuming it removed all shortcuts.
    availability_rows=[]
    for view in ['natural','matched','perturbed']:
        rows=[r for r in availability if r['view']==view and r['split']=='test']
        result=dict(view=view)
        for key in ['valid_fraction','complete_fraction','last_valid','pixel_support_fraction']:
            a=[number(r,key) for r in rows if r['label']=='1'];b=[number(r,key) for r in rows if r['label']=='0']
            result[key+'_positive_mean']=float(np.mean(a));result[key+'_negative_mean']=float(np.mean(b))
            result[key+'_paired_abs_difference']=float(np.mean(np.abs(np.array(a)-b)))
        availability_rows.append(result)
    save_csv(output/'availability_balance.csv',availability_rows)
    # Whole parameterization: fixed active structures, readout weights, fitted statistics.
    local=LocalOpponent(video['image_shape'],video['radial'],config)
    structural=[]
    for model in MAIN:
        state=json.loads((output/'models'/f'matched_{model}_{config["training_seeds"][0]}.json').read_text(encoding='utf-8'))
        preprocessing=sum(len(state.get(k,[])) for k in ['median','mean','scale'])
        preprocessing+=sum(len(state.get('marker_state',{}).get(k,[])) for k in ['median','mean','scale'])
        row=next(r for r in cost if r['view']=='matched' and r['model']==model)
        l2_used=model in ['L2','LC4+L2','MOMENT+L2','MASK-only','LEARNED-spatial']
        fixed=local.exc.nnz+local.inh.nnz if l2_used else local.radial_pool.nnz if model=='L1' else 0
        structural.append(dict(model=model,input_dimension=int(row['input_dimension']),
            trainable_parameters=int(row['trainable_parameters']),train_fitted_preprocessing_scalars=preprocessing,
            active_l2_or_l1_pool_weights=int(fixed),lc4_K_elements_in_shared_wrapper=109682,
            active_radial_direction_coefficients=int(np.count_nonzero(np.where(local.l0.support[...,None],local.l0.radial,0))),
            lc4_W_elements_in_shared_wrapper=252,lc4_folded_equivalent_elements=3484,
            centers=9,local_units=72 if l2_used or model=='L1' else 0))
    save_csv(output/'structural_complexity.csv',structural)
    # Post hoc decomposition of the coverage gap; primary all-sample results stay intact.
    primary=[r for r in predictions if r['view']=='matched' and r['split']=='test']
    first_seed=str(config['training_seeds'][0])
    eligible={r['id'] for r in primary if r['model']=='L2' and r['seed']==first_seed and r['available']=='True'}
    eligible &= {r['id'] for r in primary if r['model']=='LEARNED-spatial' and r['seed']==first_seed and r['available']=='True'}
    common_rows=[]
    for m in ['L0','L1','L2','LC4+L2','MOMENT+L2','LEARNED-spatial']:
        aps=[]
        for seed in config['training_seeds']:
            rows=[r for r in primary if r['model']==m and r['seed']==str(seed) and r['id'] in eligible]
            aps.append(average_precision(np.array([int(r['label']) for r in rows]),np.array([float(r['score']) for r in rows])))
        common_rows.append(dict(model=m,videos=len(eligible),ap_mean=float(np.mean(aps)),ap_seed_sd=float(np.std(aps,ddof=1))))
    save_csv(output/'common_coverage_posthoc.csv',common_rows)
    timing=np.load(output/'component_timing.npy')
    performance=np.array([[value(v,m) for m in MAIN] for v in ['natural','matched','perturbed']])
    fig,ax=plt.subplots(figsize=(11,4.5))
    for j,v in enumerate(['natural','matched','perturbed']):
        ax.bar(np.arange(len(MAIN))+(j-1)*.24,performance[j],width=.24,label=v)
    ax.set_xticks(np.arange(len(MAIN)),MAIN,rotation=40,ha='right');ax.set_ylabel('AP (mean of 3 seeds)')
    ax.set_ylim(0,1.04);ax.legend();fig.tight_layout();fig.savefig(output/'performance.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4))
    display=['L0','L1','L2','LEARNED-spatial','MASK-only']
    matrix=np.array([[value('matched',m,condition=c) for c in config['conditions']] for m in display])
    im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_xticks(range(10),config['conditions'],rotation=35,ha='right');ax.set_yticks(range(5),display)
    for i in range(5):
        for j in range(10):ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]<.6 else 'black',fontsize=8)
    fig.colorbar(im,ax=ax,label='AP');fig.tight_layout();fig.savefig(output/'conditions.png',dpi=160);plt.close(fig)
    # Saved example images, no new inference.
    examples=np.load(output/'examples.npz')
    fig,axes=plt.subplots(10,3,figsize=(7,19))
    for i,c in enumerate(config['conditions']):
        images=[examples[c+'_0'][0],examples[c+'_0'][-1],examples[c+'_1'][-1]]
        for j,image in enumerate(images):
            axes[i,j].imshow(image,cmap='gray',vmin=0,vmax=1);axes[i,j].axis('off')
            axes[i,j].set_title(c+' / '+['shared initial','non-contact final','contact final'][j],fontsize=7)
    fig.tight_layout();fig.savefig(output/'scene_examples.png',dpi=130);plt.close(fig)
    # Predetermined false-positive/false-negative definitions; select severity only for display.
    primary=[r for r in predictions if r['view']=='matched' and r['model']=='L2' and r['seed']==str(config['training_seeds'][0]) and r['split']=='test']
    failures=[r for r in primary if (r['label']=='1') != (r['alarm']=='True')]
    failures.sort(key=lambda r:float(r['score']) if r['label']=='1' else -float(r['score']))
    save_csv(output/'failures.csv',failures if failures else [dict(note='No operating-point errors')])
    shown=[r for r in failures if r['label']=='0'][:3]+[r for r in failures if r['label']=='1'][:3]
    if shown:
        fig,axes=plt.subplots(1,len(shown),figsize=(3*len(shown),3),squeeze=False)
        for i,r in enumerate(shown):
            scene=next(s for s in scenes if s['id']==r['id'])
            image=list(frames(scene,config,video['image_shape']))[-1]
            axes[0,i].imshow(image,cmap='gray',vmin=0,vmax=1);axes[0,i].axis('off')
            axes[0,i].set_title(f"{r['condition']}\ny={r['label']} score={float(r['score']):.2f}",fontsize=8)
        fig.subplots_adjust(top=.74,bottom=.03,left=.01,right=.99,wspace=.08)
        fig.savefig(output/'failures.png',dpi=140,bbox_inches='tight');plt.close(fig)
    lines=['# FlyNav LPLC2-inspired v0.2 正式实验报告','',
        '2026-10-29。700个独立基础场景组，400/100/200组训练/验证/测试，共1400条视频、35000帧。',
        '每对初始图像、外观与非目标条件匹配，速度不同；未来2秒接触由独立连续物理几何定义。',
        '三种训练种子、18种模型/消融、natural/matched/perturbed三视图；旧128条测试视频作为独立分布参考。',
        '主终点是matched视图末帧AP。主表为种子均值；种子不是额外独立场景。没有根据测试结果改变结构。','',
        '## 主要结果','',f'主要视图中，主模型组最高AP为 **{best}：{value("matched",best):.4f}**；含消融的全部候选最高为 **{best_all}：{value("matched",best_all):.4f}**。这只表示本次固定候选和任务范围内的点估计最高。','',
        '| 模型 | natural AP | matched AP ± 种子SD | perturbed AP | matched AUROC | 召回 | FPR | 覆盖 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in MAIN:
        sd=next(r['ap_seed_sd'] for r in summary if r['view']=='matched' and r['model']==m)
        lines.append(f'| {m} | {value("natural",m):.4f} | {value("matched",m):.4f} ± {sd:.4f} | {value("perturbed",m):.4f} | {value("matched",m,"auroc"):.4f} | {value("matched",m,"recall"):.3f} | {value("matched",m,"fpr"):.3f} | {value("matched",m,"coverage"):.3f} |')
    lines+=['','操作阈值只在各视图验证集上按FPR≤0.10选择，测试FPR不保证满足目标。全缺失回退先验并弃权，不把未知当安全。覆盖表示存在该模型所需的可用历史证据，不代表完整像素覆盖。','',
        '![三视图结果](performance.png)','','## 配对区间','',
        '200个独立测试组配对bootstrap1000次，对三个种子的AP差取均值。95%为逐比较区间；98.75%只作为四主比较的多重性参照。','',
        '| 主要比较（matched） | AP差 | 95%区间 | 98.75%区间 |','|---|---:|---|---|']
    for a,b in [('L2','L0'),('L2','LEARNED-spatial'),('LC4+L2','L2'),('L2','MASK-only')]:
        r=comp(a,b)
        lines.append(f'| {a} − {b} | {number(r,"ap_difference"):+.4f} | [{number(r,"lower95"):+.4f}, {number(r,"upper95"):+.4f}] | [{number(r,"lower98_75"):+.4f}, {number(r,"upper98_75"):+.4f}] |')
    lines+=['','## 对研究问题的回答','',
        f'1. **有效性捷径。** natural中的MASK-only AP={value("natural","MASK-only"):.4f}，matched={value("matched","MASK-only"):.4f}，perturbed={value("perturbed","MASK-only"):.4f}。matched通过对内共同支持干预，使显式标记相同，MASK-only降至机会水平是构造的结果。该诊断说明控制了所测标记，不证明所有视觉捷径已消除。底层质量像素、目标轮廓与隐含填补信息仍可能含线索。平衡统计在availability_balance.csv。',
        f'2. **局部拮抗相对全局。** L1−L0：{comparison_text("L1","L0")}。L2−L0：{comparison_text("L2","L0")}。局部整流在代数上可避免不同区域相互抵消，也可对单向平移产生正响应，因此收益必须由独立任务和消融判断。',
        f'3. **额外分支组织。** L2相对同时间滤波的L1-time：{comparison_text("L2","L1-time")}。需结合去分支、全局整流、方向置换和去时间表解释；L2同时改变归一化、抑制范围及分支相互作用，不能用L2对L1单一差值定位唯一操作。',
        f'4. **LC4互补。** LC4+L2−L2：{comparison_text("LC4+L2","L2")}。MOMENT+L2 AP={value("matched","MOMENT+L2"):.4f}，真实LC4融合AP={value("matched","LC4+L2"):.4f}。LC4→DNp02/DNp11仍是结构特征源，不改名为GF或转向命令。',
        f'5. **困难条件。** L2相对L0点估计差最大的三类为：'+ '、'.join(f'{c} ({value("matched","L2",condition=c)-value("matched","L0",condition=c):+.3f})' for c in helpful[:3])+'。正差才表示该类改善；每类只有20对，条件结果属于描述性分析，不是按类确认性结论。',
        f'6. **人工模型替代。** L2−两滤波器人工模型：{comparison_text("L2","LEARNED-spatial")}。本轮没有预定非劣界限，区间跨零不能直接宣称等价；人工模型达到更高点估计也不等于已证明所有生物机制可替代。',
        '7. **闭环条件。** 本轮不足以直接支持进入机器人闭环来验证机制优势：matched是需要反事实伴随序列的离线诊断，不能部署；还需在单序列可用接口上确认贡献和误报、预警稳定性。当前报告只给建议，没有运行机器人。',
        '8. **创新性边界。** 只在主比较、匹配人工模型、针对性消融和困难条件共同支持时，才可把相应局部操作称为候选贡献。这里没有真实LPLC2突触权重，不能把工程收益称为MaleCNS连接组不可替代机制。完整逐项证据如下。','',
        '## 消融与时间对照','',
        '| 模型 | matched AP | 相对L2的AP差（L2−本模型）及95%区间 |','|---|---:|---|']
    for m in ABLATIONS:
        if m.startswith('L2-'):
            r=comp('L2',m);text=f'{number(r,"ap_difference"):+.4f} [{number(r,"lower95"):+.4f}, {number(r,"upper95"):+.4f}]'
        else:text='时间控制；见comparisons.csv中的L2−L1-time'
        lines.append(f'| {m} | {value("matched",m):.4f} | {text} |')
    lines+=['','去LC4分支等价于L2本身，未重复训练同一个模型。去显式有效性标记不消除填补值中的隐含缺失。方向置换是工程方向组织干预，不是MaleCNS拓扑重连。','',
        '![困难条件](conditions.png)','','## 预警提前量','',
        '使用终点训练的同一头和验证阈值评价各因果前缀；只计实际接触前2秒内的首次报警。下表提前量为捕获真阳性的条件中位数，必须结合捕获率/漏检解释，不是无条件安全收益。','',
        '| 模型 | 捕获比例（种子平均） | 条件提前量中位数s（合并种子，描述性） | 负例任一前缀报警比例 |','|---|---:|---:|---:|']
    for m in MAIN:
        rows=[r for r in warnings if r['view']=='matched' and r['model']==m and r['label']=='1']
        leads=[number(r,'lead_seconds') for r in rows if r['detected']=='True']
        negatives=[r for r in warnings if r['view']=='matched' and r['model']==m and r['label']=='0']
        false_prefix=np.mean([r['any_alarm']=='True' for r in negatives])
        lines.append(f'| {m} | {len(leads)/len(rows):.3f} | {np.median(leads):.3f} | {false_prefix:.3f} |' if leads else f'| {m} | 0 | NA | {false_prefix:.3f} |')
    lines+=['','## 复杂度和实测处理时间','',
        '固定结构、训练权重和训练统计分别记录。L2有72个局部单元、9个候选中心；'+
        f'兴奋池{local.exc.nnz}个非零系数，较宽抑制池{local.inh.nnz}个。其权重是工程构造，不是突触计数。',
        '共享VideoDualPath封装包含真实LC4 K的109682个元素、W的252个元素；LC4可折叠成3484个系数，未重复优化。回放中所有模型支付该未裁剪共享封装的成本，因此时间代表当前实现，不是各算法理论最优成本。',
        'MASK-only和人工空间模型的标记计算也依赖L2/LC4支持计算；参数少不意味着完整计算更少。TTC分数是1/s，不是概率，其Brier不作概率校准解释。','',
        '| 模型 | 输入维度 | 可训练权重 | 训练预处理统计数 | 像素到分数p50/p95 ms |','|---|---:|---:|---:|---|']
    for s in structural:
        t=next(r for r in latency if r['model']==s['model'])
        lines.append(f'| {s["model"]} | {s["input_dimension"]} | {s["trainable_parameters"]} | {s["train_fitted_preprocessing_scalars"]} | {number(t,"total_ms_p50"):.2f} / {number(t,"total_ms_p95"):.2f} |')
    lines += ['',f'新基准共享前端累计{timing[:,:,0].sum():.2f}s，全部局部候选/消融累计{timing[:,:,1].sum():.2f}s，直接特征/人工输入/TTC累计{timing[:,:,2].sum():.2f}s。',
        '独立时延回放为预定20条测试视频、第一训练种子、CPU单线程设置；逐帧读入已渲染图像，计入前端、分支、因果汇总和头，不含渲染、摄像头通信、启动建池时间。逐视频末分数与缓存预测核对一致。','',
        '## 原测试分布参考','',
        '使用新natural训练模型直接评估旧测试128条视频，不用旧测试重拟合或选阈值。新旧场景/视图不同，不能把差值当成同分布算法增益。','',
        '| 模型 | 旧测试AP | 新natural AP |','|---|---:|---:|']
    for m in MAIN:lines.append(f'| {m} | {value("old_reference",m):.4f} | {value("natural",m):.4f} |')
    lines+=['','## 支持程度与下一步判断','',
        f'当前候选中主视图最优点估计为{best}。本报告不以“无显著差异”证明等价，不以单一条件或单种子宣称机制不可替代。',
        '有支持的操作应满足：去除该操作后表现下降，且收益能超过预定简单替代对照；没有同时满足者保留为未获支持。若人工滤波模型胜出，优先检查其学到的空间权重与抑制范围；若各机制均受低纹理/噪声支配，优先改善可观测性与单序列质量控制。此处是结果解释和后续建议，本轮没有追加新结构或闭环实验。','',
        '## 覆盖差异的补充分解（事后描述）','',
        '人工模型与L2的主比较同时包含可用覆盖差异。为避免把整个差值都解释成运动计算优劣，另在两者均有证据的视频上计算AP；不重新训练，不替代全样本主结果，也不将子集视为新确认实验。两者原始空间支持仍不同。','',
        '| 模型 | 共同可用视频数 | AP |','|---|---:|---:|']
    for r in common_rows:lines.append(f'| {r["model"]} | {r["videos"]} | {r["ap_mean"]:.4f} |')
    lines+=['','## 限制与产物','',
        '同高度附近恒速球体、固定相机视场、有限纹理和噪声；相机旋转不是完整自运动；没有实测机器人、真实突触抑制或分支膜电位测量。matched依赖成对反事实，对部署条件不成立；perturbed是输出特征缺失，不是完整传感器损伤。局部参数全部预先固定，未按测试调整。',
        '标记匹配结果、所有模型逐样本预测、前缀分数、完整三种子指标/区间、消融、结构复杂度和时间分别见availability_balance.csv、predictions.csv、prefix_predictions.npz、metrics.csv、comparisons.csv、structural_complexity.csv、latency.csv。',
        '失败记录为第一种子matched下L2全部操作点误报/漏报，见failures.csv；绘图只重绘保存图像或场景，不重新推理。','',
        '![场景](scene_examples.png)','','![失败示例](failures.png)','','生物依据：[Klapoetke et al., Nature 2017](https://doi.org/10.1038/nature24626)，[开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7457385/)。']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(best=best,matched_ap={m:value('matched',m) for m in MAIN}),ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    run(Path(parser.parse_args().out))
