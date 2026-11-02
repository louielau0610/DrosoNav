"""Identical source/startup-stratified updates on aggregated causal windows."""
import copy
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from research.flynav_v03.dagger_collect import KEYS


def original_bank(path):
    data=np.load(path);take=data['split']=='train'
    bank={k:data[k][take] for k in KEYS+['action','loss_valid']}
    bank['startup']=np.zeros_like(bank['loss_valid'])
    groups=data['episode'][take]
    for group in np.unique(groups):bank['startup'][np.flatnonzero(groups==group)[0],0]=True
    return bank


def sample_batch(old,new,rng,size,old_mass=.25,startup_mass=.5):
    banks=[];win=[];time=[]
    # Exact .25 old/.75 new and .5 startup within each source, batch divisible by 8.
    old_count=round(size*old_mass)
    for bank,count in [(old,old_count),(new,size-old_count)]:
        first_count=round(count*startup_mass)
        for startup,n in [(True,first_count),(False,count-first_count)]:
            choices=bank['_first' if startup else '_other']
            draw=choices[rng.integers(len(choices),size=n)]
            banks.extend([bank]*n);win.extend(draw[:,0]);time.extend(draw[:,1])
    target=torch.tensor([b['action'][w,t] for b,w,t in zip(banks,win,time)],dtype=torch.long)
    x={}
    for key in KEYS:
        a=np.stack([b[key][w] for b,w in zip(banks,win)]).copy()
        for i,t in enumerate(time):a[i,t+1:]=a[i,t]
        x[key]=torch.from_numpy(a)
    return x,target,torch.tensor(time,dtype=torch.long)


def prepare(bank):
    bank['_first']=np.argwhere(bank['loss_valid']&bank['startup'])
    bank['_other']=np.argwhere(bank['loss_valid']&~bank['startup'])
    return bank


def fit(model,old,new,config,seed,round_number):
    model.train();model.risk_head.requires_grad_(False)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=config['learning_rate'],weight_decay=config['weight_decay'])
    rng=np.random.default_rng(seed+round_number*1000)
    before={k:v.detach().clone() for k,v in model.named_parameters() if v.requires_grad}
    probe={k:torch.from_numpy(old[k][:8]) for k in KEYS}
    with torch.no_grad():prior=model(probe)['action'].argmax(-1)
    losses=[];start=perf_counter()
    for update in range(config['updates_per_round']):
        x,y,t=sample_batch(old,new,rng,config['batch_size'],config['old_data_mass'],config['startup_mass_within_source'])
        logits=model(x)['action'][torch.arange(len(t)),t]
        loss=F.cross_entropy(logits,y)
        optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        later=model(probe)['action'].argmax(-1)
        delta=sum((v-before[k]).square().sum().item() for k,v in model.named_parameters() if k in before)**.5
    return dict(updates=config['updates_per_round'],loss=float(np.mean(losses)),
        parameter_delta_norm=delta,probe_action_change_fraction=float((prior!=later).float().mean()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        fit_seconds=perf_counter()-start,loss_first=float(np.mean(losses[:16])),loss_last=float(np.mean(losses[-16:])))


def validation_key(rows,collision_limit):
    success=sum(r['success'] for r in rows);collision=sum(r['collision'] for r in rows)
    if collision>collision_limit:return None
    return (success,-collision,-sum(r['timeout'] for r in rows),-sum(r['stationary_s'] for r in rows))
