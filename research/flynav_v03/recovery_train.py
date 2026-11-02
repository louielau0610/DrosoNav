"""Same frozen final pool, initialization and updates; sampler is the intervention."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import json
from pathlib import Path
import shutil
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from research.flynav_v03.features import ROOT
from research.flynav_v03.dagger_collect import KEYS,collect_episode
from research.flynav_v03.dagger_evaluate import load_policy
from research.flynav_v03.dagger_train import validation_key
from research.flynav_v03.recovery_data import TYPES,load_pool
from research.flynav_v03.formal import save_rows
from research.flynav_v03.experiment import save_json


def make_plan(bank,cfg,seed,method):
    valid=bank['loss_valid'].ravel();kind=bank['_type'].ravel();episode=bank['_episode'].ravel()
    source=bank['_source'].ravel();first=bank['startup'].ravel();n=len(valid)
    strata=[np.flatnonzero(valid&(source==s)&(first==f)) for s,f in [(0,True),(0,False),(1,True),(1,False)]]
    normals=[a[kind[a]==0] for a in strata];weights=np.array([.125,.125,.375,.375])
    groups={k:{int(e):np.flatnonzero(valid&(kind==k)&(episode==e)) for e in np.unique(episode[valid&(kind==k)])} for k in [1,2,3]}
    plans=[];stats=[];cap=cfg['state_repeat_cap_per_epoch'];size=cfg['batch_size'];used=np.zeros(n,np.int16)
    max_epoch=np.zeros(n,np.int16);started=perf_counter();recovery_draws=0
    recovery_epoch_updates=int(np.ceil(valid.sum()/size));rec_used=np.zeros(n,np.int16);rec_max=np.zeros(n,np.int16)
    for update in range(cfg['updates']):
        if update%cfg['checkpoint_every']==0:rng=np.random.default_rng(seed+(update//cfg['checkpoint_every']+1)*1000)
        if update%cfg['logical_epoch_updates']==0:used[:]=0
        if update%recovery_epoch_updates==0:rec_used[:]=0
        batch=[];ep_counts=np.zeros(int(episode.max())+1,np.int16)
        def accept(pool):
            if not len(pool):return None
            for _ in range(8):
                sid=int(pool[rng.integers(len(pool))]);e=episode[sid]
                if used[sid]<cap and ep_counts[e]<cfg['episode_cap_per_batch'] and (kind[sid]==0 or rec_used[sid]<cfg['recovery_state_cap_per_full_pool_epoch']):return sid
            available=pool[(used[pool]<cap)&(ep_counts[episode[pool]]<cfg['episode_cap_per_batch'])&((kind[pool]==0)|(rec_used[pool]<cfg['recovery_state_cap_per_full_pool_epoch']))]
            return int(rng.choice(available)) if len(available) else None
        def add(sid):
            batch.append(sid);used[sid]+=1;ep_counts[episode[sid]]+=1
            if kind[sid]>0:rec_used[sid]+=1
        requested=int(np.floor((update+1)*size*cfg['recovery_target'])-np.floor(update*size*cfg['recovery_target'])) if method=='Recovery' else 0
        shortfall=0;fallbacks=0;type_fallbacks=0
        if method=='Standard':
            for pool,count in zip(strata,[8,8,24,24]):
                for sid in pool[rng.integers(len(pool),size=count)]:add(int(sid))
        else:
            for _ in range(requested):
                primary=1+recovery_draws%3;recovery_draws+=1;chosen=None
                for k in [primary]+[v for v in [1,2,3] if v!=primary]:
                    keys=np.array([e for e in groups[k] if ep_counts[e]<cfg['episode_cap_per_batch']],int)
                    while len(keys):
                        e=int(rng.choice(keys));chosen=accept(groups[k][e])
                        if chosen is not None:break
                        keys=keys[keys!=e]
                    if chosen is not None:break
                if chosen is None:shortfall+=1
                else:
                    type_fallbacks+=int(kind[chosen]!=primary);add(chosen)
            while len(batch)<size:
                order=list(rng.choice(4,size=4,replace=False,p=weights));chosen=None
                for i in order:
                    chosen=accept(normals[i])
                    if chosen is not None:break
                    fallbacks+=1
                if chosen is None:raise RuntimeError('Frozen normal-state repetition capacity cannot fill a batch.')
                add(chosen)
        a=np.array(batch,np.int32);plans.append(a);max_epoch=np.maximum(max_epoch,used);rec_max=np.maximum(rec_max,rec_used)
        count=np.bincount(kind[a],minlength=4)
        stats.append(dict(seed=seed,method=method,update=update+1,requested_recovery=requested,
            actual_recovery=int(count[1:].sum()),near=int(count[1]),stalled=int(count[2]),post_turn=int(count[3]),
            shortfall=shortfall,recovery_type_fallbacks=type_fallbacks,normal_capacity_fallbacks=fallbacks,old_samples=int((source[a]==0).sum()),
            distinct_states=len(np.unique(a)),distinct_episodes=len(np.unique(episode[a])),
            maximum_episode_in_batch=int(ep_counts.max()),maximum_state_in_epoch=int(used.max()),
            maximum_recovery_state_in_full_pool_epoch=int(rec_used.max())))
    plan=np.array(plans);draw_count=np.bincount(plan.ravel(),minlength=n);selected=np.flatnonzero(draw_count)
    summary=dict(seed=seed,method=method,samples=int(plan.size),recovery_samples=int((kind[plan]>0).sum()),
        recovery_fraction=float((kind[plan]>0).mean()),distinct_states=len(selected),distinct_episodes=len(np.unique(episode[selected])),
        distinct_worlds=None,distinct_segments=len(np.unique(bank['_segment'].ravel()[selected])),
        distinct_recovery_states=int((kind[selected]>0).sum()),maximum_epoch_repeat=int(max_epoch.max()),
        maximum_total_repeat=int(draw_count.max()),maximum_episode_in_batch=max(r['maximum_episode_in_batch'] for r in stats),
        recovery_epoch_updates=recovery_epoch_updates,maximum_recovery_full_pool_epoch_repeat=int(rec_max.max()),
        maximum_recovery_total_repeat=int(draw_count[valid&(kind>0)].max()),
        planning_seconds=perf_counter()-started)
    return plan,stats,summary,draw_count,max_epoch


def plans(out):
    assert (out/'data_complete.json').is_file();cfg=json.loads((out/'config.json').read_text());summaries=[]
    for seed in cfg['training_seeds']:
        bank=load_pool(out,seed)
        with (out/f'data/state_index_{seed}.csv').open(encoding='utf-8-sig') as f:index={int(r['state_id']):r for r in csv.DictReader(f)}
        for method in cfg['methods']:
            plan,stats,summary,counts,max_epoch=make_plan(bank,cfg,seed,method)
            np.savez_compressed(out/f'plans/{seed}_{method}.npz',state_id=plan)
            save_rows(out/f'plans/batch_statistics_{seed}_{method}.csv',stats)
            used=np.flatnonzero(counts);summary['distinct_worlds']=len({index[int(i)]['scene_group_id'] for i in used})
            save_rows(out/f'plans/state_repeats_{seed}_{method}.csv',[
                dict(state_id=int(i),episode_id=index[int(i)]['episode_id'],scene=index[int(i)]['scene_group_id'],
                    recovery_type=index[int(i)]['recovery_type'],segment_id=index[int(i)]['segment_id'],
                    draws=int(counts[i]),max_epoch_draws=int(max_epoch[i])) for i in used])
            summaries.append(summary);print('SAMPLER',summary,flush=True)
    save_rows(out/'sampling_summary.csv',summaries)
    with (out/'coverage.csv').open(encoding='utf-8-sig') as f:coverage=list(csv.DictReader(f))
    rare=[r for r in coverage if r['recovery_type']!='normal' and int(r['episodes'])<cfg['b_minimum_episodes_per_type']]
    shortage=[r for r in summaries if r['method']=='Recovery' and r['recovery_fraction']<cfg['recovery_target']-cfg['b_quota_shortfall_limit']]
    eligible=bool(rare or shortage)
    save_json(out/'b_eligibility.json',dict(decided_before_test=True,eligible=eligible,rare_types=rare,quota_shortfalls=shortage,
        decision='B requires a separate registration before A unblinding; finish A first.' if eligible else 'B no-go: all types have >=30 episodes and capped target is feasible.'))
    save_json(out/'plans_complete.json',dict(plans=len(summaries),new_training_labels=0))


def tensors(bank,sids):
    w=sids//16;t=sids%16;x={}
    for key in KEYS:
        a=bank[key][w].copy()
        for i,when in enumerate(t):a[i,when+1:]=a[i,when]
        x[key]=torch.from_numpy(a)
    return x,torch.tensor(bank['action'][w,t],dtype=torch.long),torch.tensor(t,dtype=torch.long)


def validate(out,model,world,scenes,strategy,seed,phase,rows):
    sub=[]
    for i,scene in enumerate(scenes):
        m,trace,*_=collect_episode(model,scene,world,query_expert=False)
        sub.append(m);rows.append(dict(strategy=strategy,seed=seed,phase=phase,scene=scene['seed'],**m))
        if i==0:save_json(out/'trajectories'/f'validation_{strategy}_{seed}_{phase}.json',dict(scene=scene,trajectory=trace))
    print(f'VALIDATION {strategy} seed={seed} updates={phase*512}: success={np.mean([r["success"] for r in sub]):.3f}, collision={np.mean([r["collision"] for r in sub]):.3f}',flush=True)
    return sub


def train_seed(out_string,seed):
    out=Path(out_string);cfg=json.loads((out/'config.json').read_text());world=json.loads((out/'world.json').read_text())
    torch.set_num_threads(1);torch.manual_seed(seed);bank=load_pool(out,seed)
    scenes=json.loads((out/'validation_scenes.json').read_text());rows=[];curves=[];selected={};started=perf_counter()
    plans={m:np.load(out/f'plans/{seed}_{m}.npz')['state_id'] for m in cfg['methods']}
    for base in cfg['models']:
        baseline=None;limit=None
        for method in cfg['methods']:
            strategy=f'{base}_{method}';model,_=load_policy(ROOT/cfg['source']/'checkpoints'/f'{base}_DAgger_{seed}_r0.pt')
            model.risk_head.requires_grad_(False)
            def save(phase):
                torch.save(dict(model=base,strategy=strategy,seed=seed,round=phase,config=world,recovery_config=cfg,state=model.state_dict()),
                    out/'checkpoints'/f'{strategy}_{seed}_r{phase}.pt')
            save(0)
            if baseline is None:
                baseline=validate(out,model,world,scenes,strategy,seed,0,rows);limit=sum(r['collision'] for r in baseline)
            else:
                for scene,m in zip(scenes,baseline):rows.append(dict(strategy=strategy,seed=seed,phase=0,scene=scene['seed'],**m))
            best=validation_key(baseline,limit);chosen=0;step_rows=[]
            before={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
            for phase in range(1,5):
                optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
                model.train();losses=[];tick=perf_counter()
                for u in range((phase-1)*cfg['checkpoint_every'],phase*cfg['checkpoint_every']):
                    x,y,t=tensors(bank,plans[method][u]);logits=model(x)['action'][torch.arange(len(t)),t]
                    loss=F.cross_entropy(logits,y);optimizer.zero_grad();loss.backward();optimizer.step()
                    losses.append(loss.item());step_rows.append(dict(strategy=strategy,seed=seed,update=u+1,loss=loss.item(),elapsed_seconds=perf_counter()-started))
                model.eval();save(phase)
                delta=sum((p-before[n]).square().sum().item() for n,p in model.named_parameters() if n in before)**.5
                curves.append(dict(strategy=strategy,seed=seed,phase=phase,updates=phase*cfg['checkpoint_every'],
                    loss=float(np.mean(losses)),fit_seconds=perf_counter()-tick,parameter_delta_norm=delta,
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
                sub=validate(out,model,world,scenes,strategy,seed,phase,rows);key=validation_key(sub,limit)
                if key is not None and key>best:best=key;chosen=phase
                save_rows(out/f'validation_{seed}.csv',rows);save_rows(out/f'train_curves_{seed}.csv',curves)
            selected[strategy]=chosen;shutil.copy2(out/'checkpoints'/f'{strategy}_{seed}_r{chosen}.pt',out/'checkpoints'/f'{strategy}_{seed}_selected.pt')
            save_rows(out/f'train_steps_{strategy}_{seed}.csv',step_rows);save_json(out/f'selected_{seed}.json',selected)
    return dict(seed=seed,selected=selected,elapsed_seconds=perf_counter()-started)


def train(out):
    assert (out/'plans_complete.json').is_file();cfg=json.loads((out/'config.json').read_text())
    with ProcessPoolExecutor(max_workers=cfg['seed_workers']) as pool:
        jobs=[pool.submit(train_seed,str(out),s) for s in cfg['training_seeds']]
        results=[j.result() for j in as_completed(jobs)]
    save_json(out/'training_complete.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--stage',choices=['plans','train'],required=True);a=p.parse_args()
    (plans if a.stage=='plans' else train)(ROOT/a.out)
