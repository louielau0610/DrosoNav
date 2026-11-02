"""Analyze saved independent predictions; never train or select by test scores."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from learnable_data import NAMES, SEEDS, write_csv, write_json

BUDGETS = [0,16,64,256]
X = np.log1p(BUDGETS) / np.log(257)
AUC_WEIGHTS = np.array([(X[1]-X[0])/2,(X[2]-X[0])/2,(X[3]-X[1])/2,(X[3]-X[2])/2])
DISPLAY = ['O','R mean','GRU','LSTM','FF']
COLORS = dict(zip(DISPLAY,['#1565c0','#777777','#ef6c00','#7b1fa2','#00897b']))


def read_csv(path):
    with Path(path).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def table(rows, fields):
    result=['| '+' | '.join(fields)+' |','|'+'|'.join(['---']*len(fields))+'|']
    for row in rows:
        result.append('| '+' | '.join(str(row.get(k,'NA')) for k in fields)+' |')
    return '\n'.join(result)


def bootstrap(clean, damage):
    """Scene-paired, graph-then-seed hierarchical percentile intervals."""
    rng=np.random.default_rng(202610289)
    b=2000
    scene_weights={key:rng.multinomial(1024,np.full(1024,1/1024),size=b).astype(np.float64)/1024
                   for key in ['clean','D1','D2']}
    seed_weights={name:rng.multinomial(3,[1/3]*3,size=b)/3 for name in NAMES}
    graph_weights=rng.multinomial(8,[1/8]*8,size=b)/8

    def mean_seed(name, values, condition):
        return ((scene_weights[condition] @ values.T)*seed_weights[name]).sum(axis=1)

    def describe(metric,condition,values):
        samples={name:mean_seed(name,val,condition) for name,val in values.items()}
        samples['R mean']=sum(graph_weights[:,j]*samples[f'R{j+1}'] for j in range(8))
        points={name:float(val.mean()) for name,val in values.items()}
        points['R mean']=float(np.mean([points[f'R{j}'] for j in range(1,9)]))
        rows=[]
        for comparator in ['R mean','GRU','LSTM','FF']:
            interval=np.quantile(samples['O']-samples[comparator],[.025,.975])
            rows.append(dict(metric=metric,condition=condition,focal='O',comparator=comparator,
                             difference=points['O']-points[comparator],ci95_low=float(interval[0]),
                             ci95_high=float(interval[1]),resamples=b,
                             unit='paired scenes; topology graph; initialization seed'))
        return rows,samples,points

    rows,_,_=describe('clean_success','clean',clean)
    summary_samples,summary_points={},{}
    for k,condition in enumerate(['D1','D2']):
        for j,budget in enumerate(BUDGETS):
            values={name:val[:,k,j] for name,val in damage.items()}
            new,_,_=describe(f'P_{budget}',condition,values); rows.extend(new)
            if budget:
                values={name:val[:,k,j]-val[:,k,0] for name,val in damage.items()}
                new,_,_=describe(f'gain_{budget}',condition,values); rows.extend(new)
        values={name:np.einsum('sbn,b->sn',val[:,k],AUC_WEIGHTS) for name,val in damage.items()}
        new,samples,points=describe('adaptation_AUC',condition,values); rows.extend(new)
        summary_samples[condition],summary_points[condition]=samples,points
        values={name:np.einsum('sbn,b->sn',val[:,k],AUC_WEIGHTS)-val[:,k,0] for name,val in damage.items()}
        new,_,_=describe('gain_AUC',condition,values); rows.extend(new)
    for comparator in ['R mean','GRU','LSTM','FF']:
        boot=np.mean([summary_samples[d]['O']-summary_samples[d][comparator] for d in ['D1','D2']],axis=0)
        point=np.mean([summary_points[d]['O']-summary_points[d][comparator] for d in ['D1','D2']])
        lo,hi=np.quantile(boot,[.025,.975])
        rows.append(dict(metric='adaptation_AUC',condition='D1_D2_mean',focal='O',comparator=comparator,
                         difference=float(point),ci95_low=float(lo),ci95_high=float(hi),resamples=b,
                         unit='paired scenes within each damage; topology graph; initialization seed'))
    return rows


def grouped(values):
    result={name:np.array(val) for name,val in values.items()}
    rewired=[result[f'R{j}'] for j in range(1,9) if f'R{j}' in result]
    if rewired: result['R mean']=np.concatenate(rewired,axis=0)
    return result


def plot_all(out,curves,clean_rows,damage,efficiency,full):
    label='Complete preregistered budget' if full else 'INCOMPLETE execution; available runs only'
    fig,ax=plt.subplots(figsize=(8.6,5))
    for graph in [f'R{i}' for i in range(1,9)]:
        group=[r for r in curves if r['selected_candidate'] and r['model']==graph]
        steps=sorted(set(int(r['samples_seen']) for r in group))
        if steps:
            ys=[np.mean([float(r['test_success']) for r in group if int(r['samples_seen'])==s]) for s in steps]
            ax.plot(steps,ys,color='#999999',alpha=.35,lw=.7)
    for name in DISPLAY:
        group=[r for r in curves if r['selected_candidate'] and
               (r['model']==name or (name=='R mean' and r['model'].startswith('R')))]
        steps=sorted(set(int(r['samples_seen']) for r in group))
        if steps:
            ys=[np.mean([float(r['test_success']) for r in group if int(r['samples_seen'])==s]) for s in steps]
            ax.plot(steps,ys,label=name,color=COLORS[name],marker='.',markersize=3)
    ax.set(xscale='log',xlabel='Cumulative training presentations (4096 distinct scenes maximum)',
           ylabel='Independent clean-test success',ylim=(0,1),title=label)
    if ax.lines: ax.legend()
    fig.tight_layout(); fig.savefig(out/'clean_learning_curves.png',dpi=170); plt.close(fig)
    values=grouped(damage)
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),sharey=True)
    for k,d in enumerate(['D1','D2']):
        names=[n for n in DISPLAY if n in values]
        for j,n in enumerate(names):
            v=values[n][:,k,0].mean(axis=-1)
            axes[k].bar(j,v.mean(),color=COLORS[n],alpha=.75)
            axes[k].scatter(np.full(len(v),j),v,color='#222222',s=8,alpha=.5)
        axes[k].set(xticks=range(len(names)),xticklabels=names,title=d+' zero-shot',ylim=(0,1))
    axes[0].set_ylabel('Independent damaged-test success; no update')
    fig.suptitle(label); fig.tight_layout(); fig.savefig(out/'zero_shot_degradation.png',dpi=170); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,8),sharex=True)
    for k,d in enumerate(['D1','D2']):
        for graph in [f'R{i}' for i in range(1,9)]:
            if graph not in values: continue
            p=values[graph][:,k].mean(axis=-1)
            axes[0,k].plot(np.log1p(BUDGETS),p.mean(axis=0),color='#999999',alpha=.35,lw=.7)
            axes[1,k].plot(np.log1p(BUDGETS),(p-p[:,0,None]).mean(axis=0),color='#999999',alpha=.35,lw=.7)
        for name in DISPLAY:
            if name not in values: continue
            p=values[name][:,k].mean(axis=-1)
            axes[0,k].plot(np.log1p(BUDGETS),p.mean(axis=0),'-o',label=name,color=COLORS[name])
            axes[1,k].plot(np.log1p(BUDGETS),(p-p[:,0,None]).mean(axis=0),'-o',label=name,color=COLORS[name])
        axes[0,k].set(title=d,ylim=(0,1),ylabel='Absolute success')
        axes[1,k].set(xticks=np.log1p(BUDGETS),xticklabels=BUDGETS,xlabel='Independent feedback scenes (log1p scale)',ylabel='Gain from zero-shot')
        axes[1,k].axhline(0,color='#bbbbbb',lw=.7)
    if axes[0,0].lines: axes[0,0].legend()
    fig.suptitle(label); fig.tight_layout(); fig.savefig(out/'adaptation_curves.png',dpi=170); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.6))
    for k,target in enumerate([.8,.9]):
        for j,name in enumerate(DISPLAY):
            rs=[r for r in efficiency if r['target_validation_accuracy']==target and
                (r['model']==name or (name=='R mean' and r['model'].startswith('R')))]
            reached=[r['samples_seen'] for r in rs if r['samples_seen'] is not None]
            if reached: axes[k].scatter(j+np.linspace(-.07,.07,len(reached)),reached,color=COLORS[name],alpha=.7)
            axes[k].text(j,90000,f'{len(reached)}/{len(rs)}',ha='center',fontsize=8)
        axes[k].set(xticks=range(5),xticklabels=DISPLAY,xlim=(-.45,4.45),yscale='log',ylim=(100,130000),
                    title=f'Validation target {target:.0%}; counts reached / completed',ylabel='Training presentations at first crossing')
    fig.suptitle(label); fig.tight_layout(); fig.savefig(out/'sample_efficiency_comparison.png',dpi=170); plt.close(fig)


def analyze(out):
    records=[json.loads(p.read_text()) for p in sorted((out/'runs').glob('*_complete.json'))]
    full=len(records)==36
    curves,clean_rows,adapt_rows,profile,efficiency=[],[],[],[],[]
    clean_arrays,damage_arrays={},{}
    with np.load(out/'datasets/clean_test.npz') as d: clean_y=d['y'].copy()
    truth={}
    for condition in ['D1','D2']:
        with np.load(out/f'datasets/{condition}_test.npz') as d:
            truth[condition]={k:d[k].copy() for k in ['y','scene_id','clearance']}
    by_key={(r['model'],r['seed']):r for r in records}
    for path in sorted((out/'runs').glob('*_curve.csv')):
        for row in read_csv(path):
            r=by_key.get((row['model'],int(row['seed'])))
            row['selected_candidate']=bool(r and float(row['learning_rate'])==r['chosen']['learning_rate'])
            curves.append(row)
    for record in records:
        name,seed=record['model'],record['seed']
        tag=f'{name}_{seed}'
        chosen=record['chosen']
        clean_rows.append(dict(model=name,seed=seed,success=record['clean_success'],
            selected_lr=chosen['learning_rate'],best_samples_seen=chosen['best_samples_seen'],
            validation_loss=chosen['best_validation_loss'],parameters=chosen['parameters']))
        selected_curve=[r for r in curves if r['model']==name and int(r['seed'])==seed and r['selected_candidate']]
        for target in [.8,.9]:
            hits=[int(r['samples_seen']) for r in selected_curve if float(r['validation_accuracy'])>=target]
            efficiency.append(dict(model=name,seed=seed,target_validation_accuracy=target,
                                   samples_seen=min(hits) if hits else None))
        profile.append(dict(model=name,seed=seed,parameters=chosen['parameters'],hidden_size=chosen['hidden_size'],
            selected_candidate_training_s=chosen['training_seconds'],
            both_candidate_training_s=sum(r['training_seconds'] for r in record['candidates']),
            candidate_wall_s=(sum(r['candidate_wall_seconds'] for r in record['candidates'])
                              if all(r['candidate_wall_seconds'] is not None for r in record['candidates']) else None),
            adaptation_total_s=sum(r['adaptation_seconds'] for r in record['adaptation']),
            inference_trial_ms=record['inference_trial_ms'],inference_step_ms=record['inference_step_ms']))
        with np.load(out/f'predictions/{tag}_clean.npz') as p:
            clean_action=p['probabilities'].argmax(1)
            clean_arrays.setdefault(name,[]).append((clean_action==clean_y).astype(float))
            clean_rows[-1]['left_actions']=int(np.count_nonzero(clean_action==0))
            clean_rows[-1]['constant_policy']=bool(np.unique(clean_action).size==1)
        array=np.empty((2,4,1024))
        for k,damage in enumerate(['D1','D2']):
            zero=next(r['test_success'] for r in record['adaptation'] if r['damage']==damage and r['budget']==0)
            for j,budget in enumerate(BUDGETS):
                row=next(r for r in record['adaptation'] if r['damage']==damage and r['budget']==budget)
                adapt_rows.append(dict(row,gain=row['test_success']-zero))
                with np.load(out/f'predictions/{tag}_{damage}_{budget}.npz') as p:
                    array[k,j]=(p['probabilities'].argmax(1)==truth[damage]['y'])
        damage_arrays.setdefault(name,[]).append(array)
    clean_arrays={n:np.stack(v) for n,v in clean_arrays.items()}
    damage_arrays={n:np.stack(v) for n,v in damage_arrays.items()}
    write_csv(out/'clean_learning_curves.csv',curves,fields=['model','seed','learning_rate','epoch','samples_seen','distinct_scenes','train_loss','validation_loss','validation_accuracy','test_success','parameters','training_seconds','selected_candidate'])
    write_csv(out/'clean_test_results.csv',clean_rows,fields=['model','seed','success','selected_lr','best_samples_seen','validation_loss','parameters','left_actions','constant_policy'])
    write_csv(out/'adaptation_curves.csv',adapt_rows,fields=['model','seed','damage','budget','test_success','test_loss','adaptation_seconds','gradient_updates','gain'])
    write_csv(out/'compute_profile.csv',profile,fields=['model','seed','parameters','hidden_size','selected_candidate_training_s','both_candidate_training_s','candidate_wall_s','adaptation_total_s','inference_trial_ms','inference_step_ms'])
    write_csv(out/'sample_efficiency.csv',efficiency,fields=['model','seed','target_validation_accuracy','samples_seen'])
    with (out/'adaptation_trials.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['model','seed','damage','budget','scene_id','target','action','probability_left','success','chosen_clearance_m'])
        for record in records:
            name,seed=record['model'],record['seed']
            for damage in ['D1','D2']:
                t=truth[damage]
                for budget in BUDGETS:
                    with np.load(out/f'predictions/{name}_{seed}_{damage}_{budget}.npz') as p:
                        prob=p['probabilities']; action=prob.argmax(1)
                    w.writerows([name,seed,damage,budget,int(s),int(y),int(a),float(pl),int(a==y),float(c[a])]
                                for s,y,a,pl,c in zip(t['scene_id'],t['y'],action,prob[:,0],t['clearance']))
    comparisons=bootstrap(clean_arrays,damage_arrays) if full else []
    write_csv(out/'paired_comparisons.csv',comparisons,fields=['metric','condition','focal','comparator','difference','ci95_low','ci95_high','resamples','unit'])
    auc_rows=[]
    for record in records:
        for d in ['D1','D2']:
            p=np.array([next(r['test_success'] for r in record['adaptation'] if r['damage']==d and r['budget']==n) for n in BUDGETS])
            auc_rows.append(dict(model=record['model'],seed=record['seed'],damage=d,
                                 adaptation_AUC=float(p@AUC_WEIGHTS),gain_AUC=float(p@AUC_WEIGHTS-p[0])))
    write_csv(out/'adaptation_auc.csv',auc_rows,fields=['model','seed','damage','adaptation_AUC','gain_AUC'])
    plot_all(out,curves,clean_rows,damage_arrays,efficiency,full)
    report(out,records,clean_rows,adapt_rows,auc_rows,comparisons,profile,efficiency,full)
    write_json(out/'analysis_status.json',dict(completed_runs=len(records),planned_runs=36,
        full_protocol_complete=full,intervals_computed=full,trial_rows=len(records)*2*4*1024))
    print('analyzed',len(records),'of 36 complete configurations',flush=True)


def report(out,records,clean,adapt,aucs,comparisons,profile,efficiency,full):
    config=json.loads((out/'model_config.json').read_text(encoding='utf-8'))
    python=config.get('runtime_python','/opt/malecns-learning-venv/bin/python')
    lines=['# MaleCNS 可学习拓扑先验与感知损伤后适应：运行报告','',
           ('**完整预定预算已完成：36个模型×种子配置、72次候选训练、216次非零预算适应。**' if full else
            f'**执行未完成：{len(records)}/36个完整模型×种子配置。以下只描述实测可用结果，不作为完整正式结论。**'),'',
           '本轮采用新的trainable_rate_v2模型、固定工程感觉编码、统一学习动作头和梯度更新。历史能力面板与感知退化实验原样保留。',
           '主要终点为独立损伤测试成功率对log(1+N)的归一化适应面积；零样本水平和更新增益分别报告。',
           '正常独立测试1024场景，D1/D2各1024场景，合计3072个独立测试场景；同场景的训练种子、模型、预算和学习曲线复测不是新增独立场景。训练基础场景4096个，重复呈现次数另外记录。']
    summary=[]
    for name in NAMES:
        c=[r['success'] for r in clean if r['model']==name]
        if not c: continue
        row={'模型':name,'种子数':len(c),'正常成功率':f'{np.mean(c):.4f}'}
        for d in ['D1','D2']:
            for n in BUDGETS:
                vals=[r['test_success'] for r in adapt if r['model']==name and r['damage']==d and r['budget']==n]
                row[f'{d}/{n}']=f'{np.mean(vals):.4f}'
            row[f'{d}/AUC']=f"{np.mean([r['adaptation_AUC'] for r in aucs if r['model']==name and r['damage']==d]):.4f}"
        summary.append(row)
    lines+=['','## 绝对成功率与主要面积','',table(summary,['模型','种子数','正常成功率']+[f'{d}/{n}' for d in ['D1','D2'] for n in BUDGETS]+['D1/AUC','D2/AUC']),
            '', '各训练种子的完整数字见clean_test_results.csv、adaptation_curves.csv和adaptation_auc.csv。R1–R8分别保留，不把24个训练结果当24张独立拓扑。']
    constants=[r for r in clean if r['constant_policy']]
    if constants:
        lines+=['', '**初始化与优化限制：** '+str(len(constants))+'个已完成模型种子配置在所选正常检查点对全部1024个正常测试场景作同一动作。'+
                '这些是实际argmax常数策略，没有弃权阈值；完整策略计数与验证损失见clean_test_results.csv。'+
                '模型/种子为'+ '、'.join(f"{r['model']}/{r['seed']}" for r in constants)+'。'+
                '不同种子已学习成功的同类结构说明不能把所有低分解释为结构容量绝对不足；有限训练预算、初始化和受约束参数化造成的优化敏感性仍无法完全分离。没有追加轮次、改初始化或挑选种子。']
    if full:
        main=[r for r in comparisons if r['metric']=='adaptation_AUC']
        comp=[dict(条件=r['condition'],比较='O − '+r['comparator'],差值=f"{r['difference']:.4f}",
                   区间=f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]") for r in main]
        lines+=['','## 配对主要差值','',table(comp,['条件','比较','差值','区间']),
                '', '区间为2000次场景配对、图再种子分层bootstrap的探索性95%区间；只有一张原图和每模型三个种子。3个百分点是工程关注尺度，不是显著性界。']
        gain_comp=[dict(条件=r['condition'],比较='O − '+r['comparator'],增益面积差=f"{r['difference']:.4f}",
                        区间=f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]") for r in comparisons if r['metric']=='gain_AUC']
        lines+=['','### 更新收益的单独比较','',table(gain_comp,['条件','比较','增益面积差','区间']),
                '', '该表是相对各自N=0的更新收益之差，不能用绝对面积较高替代此项。所有逐预算差值也保留在paired_comparisons.csv。']
    lines+=['','## 七个研究问题','']
    if full:
        def family(name,rows):
            return [r for r in rows if (r['model']==name or (name=='R mean' and r['model'].startswith('R')))]
        def contrast(metric,condition,other):
            r=next(r for r in comparisons if r['metric']==metric and r['condition']==condition and r['comparator']==other)
            return f"{100*r['difference']:+.2f}个百分点，95%区间[{100*r['ci95_low']:+.2f}, {100*r['ci95_high']:+.2f}]"
        clean_means={n:np.mean([r['success'] for r in family(n,clean)]) for n in DISPLAY}
        threshold=[]
        for n in DISPLAY:
            e=[r for r in family(n,efficiency) if r['target_validation_accuracy']==.8]
            hit=[r['samples_seen'] for r in e if r['samples_seen'] is not None]
            threshold.append(f"{n} {len(hit)}/{len(e)}个种子配置达到80%"+
                             (f"，达标者呈现数中位{np.median(hit):.0f}" if hit else ''))
        lines+=['**1. 是否比匹配重连更容易学会避障？** 本轮未得到更容易学习的证据。'+
                f"正常成功率O={clean_means['O']:.4f}、八图R均值={clean_means['R mean']:.4f}；O−R差为"+
                contrast('clean_success','clean','R mean')+'。样本效率另见固定验证目标的到达记录；最终正确率不能单独证明学得更快。',
                '', '**2. 是否比GRU/LSTM更省训练样本？** 没有。'+
                f"正常GRU={clean_means['GRU']:.4f}、LSTM={clean_means['LSTM']:.4f}。"+'；'.join(threshold)+
                '。达到目标的呈现数与达标覆盖一起判断；NA表示20轮内未达到。最多4096个独立训练场景，后续是重复优化。','']
        family_summary=[]
        zero_leaders,absolute_leaders={},{}
        for d in ['D1','D2']:
            rankings=[]
            for n in BUDGETS:
                means={name:np.mean([r['test_success'] for r in family(name,adapt) if r['damage']==d and r['budget']==n]) for name in DISPLAY}
                top=max(means,key=means.get); rankings.append(f'N={n}: {top}={means[top]:.4f}')
                if n==0: zero_leaders[d]=(top,means[top])
            lines.append(f'{d}绝对成功率点估计最高：'+ '；'.join(rankings)+'。')
            for name in DISPLAY:
                ar=[r for r in family(name,aucs) if r['damage']==d]
                family_summary.append(dict(损伤=d,系统=name,绝对面积=f"{np.mean([r['adaptation_AUC'] for r in ar]):.4f}",
                                            更新增益面积=f"{np.mean([r['gain_AUC'] for r in ar]):+.4f}"))
            absolute={name:np.mean([r['adaptation_AUC'] for r in family(name,aucs) if r['damage']==d]) for name in DISPLAY}
            gains={name:np.mean([r['gain_AUC'] for r in family(name,aucs) if r['damage']==d]) for name in DISPLAY}
            best_abs,best_gain=max(absolute,key=absolute.get),max(gains,key=gains.get)
            absolute_leaders[d]=best_abs
            lines+=['',f'{d}完整绝对面积点估计最高为{best_abs}（{absolute[best_abs]:.4f}）；相对N=0的增益面积点估计最高为{best_gain}（{gains[best_gain]:+.4f}）。模型间正式证据以O的预定配对差值区间为准，不把点估计第一名当作全模型显著最快。','']
        own_gains={d:np.mean([r['gain_AUC'] for r in family('O',aucs) if r['damage']==d]) for d in ['D1','D2']}
        lines+=['**3. 谁在不更新时最鲁棒？** 按预定绝对P_damage(0)，'+
                '，'.join(f"{d}为{zero_leaders[d][0]}（{zero_leaders[d][1]:.4f}）" for d in ['D1','D2'])+
                '。这与少样本更新收益不同，也不可与不同clean测试场景简单逐例相减。',
                '', '**4. 16/64/256反馈后谁恢复最快？** 完整绝对适应面积最高者为'+
                '、'.join(f'{d}: {absolute_leaders[d]}' for d in ['D1','D2'])+
                '；高基础表现不能被称为更快恢复。请结合下表自身更新增益与前述逐预算性能判断；逐预算第一名仅作描述，不作为主要获胜证据。',
                '',table(family_summary,['损伤','系统','绝对面积','更新增益面积']),'',
                '**5. 收益来自哪里？** 原图D1/D2增益面积约为'+
                '/'.join(f'{100*own_gains[d]:+.2f}' for d in ['D1','D2'])+
                '个百分点。绝对面积与自身更新增益应分开：门控网络在部分小样本预算发生性能损失，使O相对它们的增益差可以为正；这不能单独证明原图快速恢复，仍须看O自身改善幅度及O−R的同参数化比较。']
        overall=[r for r in comparisons if r['metric']=='adaptation_AUC' and r['condition']=='D1_D2_mean']
        supports=all(r['ci95_low']>0 for r in main if r['condition'] in ['D1','D2'] and r['comparator'] in ['R mean','GRU','LSTM'])
        lead=('两类损伤的主要适应面积均支持原图相对匹配重连及GRU/LSTM的候选优势。' if supports else
              '本轮没有建立原图在两类损伤下同时优于匹配重连和GRU/LSTM的少样本适应优势。')
        lines[4:4]=['**研究判断：'+lead+'**','']
        lines+=['', '跨损伤主要面积差：'+'；'.join(n+' '+contrast('adaptation_AUC','D1_D2_mean',n) for n in ['R mean','GRU','LSTM','FF'])+'。']
        worse=[r['comparator'] for r in overall if r['comparator'] in ['GRU','LSTM'] and r['ci95_high']<0]
        null_r=next(r for r in overall if r['comparator']=='R mean')
        if worse:
            lines.append('按用户预先判断框架，相对'+ '/'.join(worse)+'的主要面积表现符合结果E：当前MaleCNS实现未展示竞争优势。')
        if null_r['ci95_low']<=0<=null_r['ci95_high']:
            lines.append('相对匹配重连没有原图特有优势的明确证据，与结果D的未发现优势相符；区间含0不构成严格等效性证明。绝对面积差区间远宽于预定3个百分点工程尺度，三个种子尚不能精确排除该尺度的潜在差异。')
        structure_answer=('本轮主要面积相对重连及GRU/LSTM的差值区间均在0以上，可作为候选证据；仍不是生物学习机制证明。' if supports else
             '未获得同时优于匹配重连及标准门控网络的主要适应面积证据；本轮不据个别预算点开展motif搜索。')
    else:
        lines+=['1. 原图与八张重连的正常学习效率：证据不足，预定图/种子尚未全部完成。',
                '2. 原图与GRU/LSTM样本效率：证据不足，不能以未完成配置的子集正式排序。',
                '3. 无更新损伤鲁棒性：可用配置见绝对成绩表，完整比较待运行。',
                '4. 16/64/256条反馈后的恢复：可用配置见适应曲线，完整主要面积比较待运行。',
                '5. 优势来源：正常性能、N=0与gain已分开保存；尚不做总体归因。',
                '']
        structure_answer='当前运行证据不足，不能推进motif定位。'
    cost_rows=[]
    for name in NAMES:
        ps=[r for r in profile if r['model']==name]
        if not ps: continue
        row={'模型':name,'参数':ps[0]['parameters'],'双lr训练秒':f"{np.mean([r['both_candidate_training_s'] for r in ps]):.1f}",
             '单步毫秒':f"{np.mean([r['inference_step_ms'] for r in ps]):.4f}"}
        for target in [.8,.9]:
            vals=[r['samples_seen'] for r in efficiency if r['model']==name and r['target_validation_accuracy']==target]
            reached=[v for v in vals if v is not None]
            row[f'验证{target:.0%}']=f'{np.median(reached):.0f} ({len(reached)}/{len(vals)})' if reached else f'NA (0/{len(vals)})'
        cost_rows.append(row)
    lines+=['','## 计算成本与学习效率','', '**6. 收益是否值得计算成本？** 以下是实际计时与参数；不能只报成功率而隐藏稀疏内核代价。计时含实现差异，不是纯结构复杂度。FF单步为40帧窗口的等价摊销。',
            '',table(cost_rows,['模型','参数','双lr训练秒','单步毫秒','验证80%','验证90%'])]
    if profile:
        lines+=['',f"已完成配置的候选训练纯更新总计{sum(r['both_candidate_training_s'] for r in profile):.1f}秒；"+
                f"适应（含反馈收集及适应检查点保存）总计{sum(r['adaptation_total_s'] for r in profile):.1f}秒。"+
                '表内双lr训练秒为每个模型跨完成种子的均值，包含两候选的更新成本。完整候选墙钟另存compute_profile.csv，包含候选内验证、测试及每轮恢复文件I/O，初始化与CUDA捕获预热不计入该字段。']
    if full:
        ospeed=np.mean([r['inference_step_ms'] for r in profile if r['model']=='O'])
        gspeed=np.mean([r['inference_step_ms'] for r in profile if r['model']=='GRU'])
        lines+=['',f'O与GRU的单步推理时间比为{ospeed/gspeed:.2f}；两者参数相近。'+
                ('主要适应成绩存在候选收益，是否值得成本须按具体部署约束判断。' if supports else '未建立同时优于重连和门控网络的主要适应收益，本轮没有证据支持为原图结构支付额外推理成本。'),
                '验证目标的中位呈现数仅在达标种子中计算，未达标者保留NA，不把删去未达标后的中位数当作全部种子的无偏效率估计。']
    lines+=['','**7. 是否支持下一轮结构定位？** '+structure_answer]
    pilot_file=out/'numerical_pilot.json'
    if pilot_file.exists():
        pilot=json.loads(pilot_file.read_text())
        lines+=['',f"数值预运行设备：{pilot['gpu'] or pilot['device']}，PyTorch {pilot['torch_version']}。按eager预运行小批吞吐外推的72次候选训练纯更新时间约{pilot['estimated_candidate_training_hours']:.2f}小时；这不是实测完整运行时间。正式O/R训练使用经前向/梯度容差核对的固定CSR CUDA计算图重放，减少调度开销；方程、参数和优化规则不变，实际成本以compute_profile.csv为准。",
                '必要校验：稀疏前向与边权/状态导数对照小图稠密式、所有模型端到端梯度、重复试次零初态、扇区覆盖、整扇区损伤、场景划分及图匹配。预运行权重丢弃、不用于科学结论。']
    cat=json.loads((out/'graph_catalog.json').read_text())
    retention=[r['original_edge_retention'] for r in cat['rewires'].values()]
    lines+=['','## 归因与实现边界','',
            f"八张重连保留原边比例{min(retention):.4f}–{max(retention):.4f}；23,293条接口/自环边固定，42,081条内部边可参与交换。类型块与密度限制混合，结论仅限输入输出接口固定的受约束零模型。",
            '感觉是工程化32扇区/模态特征，非像素或生理LC4/LPLC2模型；合成动态圆障碍任务限定于存在唯一明确安全动作的场景。25ms离散碰撞评估与受限左右动作不等于真实机器人安全验证。没有Hebbian、STDP、调质、在线探索或生物可塑性主张。',
            '扇区到细胞按bodyId循环分配，没有依据真实感受野做生物空间对齐。因此本轮检验这个固定工程接口下的结构先验，不评价未知的原生视网膜拓扑映射。正常学习曲线使用最终按验证损失选择的学习率候选；早期预算曲线没有单独嵌套选参，不能解释为从未接触更大预算选参信息的独立小数据实验。',
            '统一输出头修正历史幅度弃权问题；O/R只读取预定DNp01，不绕过网络读取原感觉。GRU/LSTM使用二维瓶颈与相同动作头。GRU/LSTM不具有递质符号约束，参数匹配控制容量但不是所有架构约束都相同；统一AdamW超参也不使log幅度与无约束权重参数化等价。内部拓扑的归因主要依赖O与R的同参数化比较。FF是显式小容量直接通路基线，其落后不能单独证明递归因果必要。',
            '主指标绝对面积同时包含零样本水平；gain面积用于区分固定鲁棒性和权重更新贡献。所有测试不用于调参；正常检查点由验证损失选择，适应不看测试早停。',
            '', '## 执行与复现','',
            '完整剩余清单见execution_status.json。训练候选、最佳模型、反馈动作/正确性和独立测试预测都保留。分析命令只读取记录、不重新训练。',
            '```bash',
            f'{python} analysis/learnable_run.py run --output results/learnable_adaptation_20261028_01',
            f'{python} analysis/learnable_analyze.py --output results/learnable_adaptation_20261028_01','```',
            '', '## 图与数据','',
            '![正常学习](clean_learning_curves.png)','![零样本损伤](zero_shot_degradation.png)',
            '![适应曲线](adaptation_curves.png)','![样本效率](sample_efficiency_comparison.png)',
            '', '所有主要交付CSV保留原始绝对成功率。clean_learning_curves.csv含两候选曲线和验证选择标记；adaptation_trials.csv每行是一个独立场景下的模型预测，同场景跨模型/预算不能重复计为独立统计单位。',
            '', '参考：[Cho等，2026](https://arxiv.org/abs/2610.10014)；[Wang与Chen，2026](https://arxiv.org/abs/2607.00025)。文献界定研究范围，不作为本轮实测结果。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    analyze(parser.parse_args().output.resolve())
