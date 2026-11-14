"""Grouped full-interaction branch supervision, with explicit censoring."""
import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from .action_study import ROOT,OLD,read_trace,job
from .action_value import ActionValue,with_history,ACTION_FEATURES
from .experiment import write_json
from channel_competition.dynamic_experiment import navigate


def outcome_loss(probability,predicted_seconds,status,duration,indices):
    """Censoring constrains duration from below, never labels it a failure."""
    target=torch.tensor((status=='complete').astype(np.float32))
    known=torch.tensor(status!='censored');exact=torch.tensor(status=='complete')
    censored=torch.tensor(status=='censored');seconds=torch.as_tensor(duration,dtype=torch.float32)
    idx=torch.as_tensor(indices,dtype=torch.bool);observed=idx&known
    classification=F.binary_cross_entropy(probability[observed],target[observed]) if observed.any() else probability.sum()*0.
    observed_time=idx&exact
    timing=F.smooth_l1_loss(predicted_seconds[observed_time]/30.,seconds[observed_time]/30.) if observed_time.any() else predicted_seconds.sum()*0.
    cut=idx&censored
    survival=F.relu((seconds[cut]-predicted_seconds[cut])/30.).square().mean() if cut.any() else predicted_seconds.sum()*0.
    return classification+timing+survival


def branches(source_name='origin_fix',batch='action'):
    source=ROOT/source_name;folder=ROOT/f'{batch}_branches';folder.mkdir(exist_ok=False)
    protocol=json.loads((source/'protocol.json').read_text())
    episodes=json.loads((source/'episodes.json').read_text());jobs=[];families=[]
    for row in episodes:
        checkpoint_source=source;checkpoint_label=f'public_s{row["seed"]}'
        if batch=='public' and row['seed']==29121:
            # Use the exact reviewed decision state. Both new public contracts
            # regressed, so the final readout follows the retained public policy.
            checkpoint_source=ROOT/'diagnosis';checkpoint_label='cost_only'
            row=json.loads((checkpoint_source/'cost_only_phase_shift_s29121.json').read_text())
        frames=read_trace(row['diagnostic_trace'])
        choices=[f for f in frames if f['step'] in (250,510,900) and f['feasible'].any()]
        choices=choices if len(choices)<=2 else [choices[0],choices[-1]]
        for frame in choices:
            step=frame['step'];valid=frame['feasible'];wait=np.maximum(0.,(frame['departure']-step)*.02)
            candidates=[int(frame['selected'])]
            for mask in (valid&(frame['speeds']>0)&(wait==0),valid&(wait>0),valid&(frame['speeds']<0)):
                if mask.any():candidates.append(int(np.argmin(np.where(mask,frame['cost'],np.inf))))
            # Supplement with a different corridor when immediate/default are
            # the same action. Deduplicate implementations, not identity labels.
            candidates.extend(np.flatnonzero(valid)[np.argsort(frame['cost'][valid])].tolist())
            unique=[];signatures=[]
            for candidate in candidates:
                signature=tuple(np.round(frame['routes'][candidate].ravel(),6))+(
                    round(float(frame['speeds'][candidate]),6),int(frame['departure'][candidate]))
                if signature not in signatures:unique.append(candidate);signatures.append(signature)
                if len(unique)==4:break
            family=f's{row["seed"]}_step{step}'
            families.append(dict(family=family,seed=row['seed'],step=step,candidates=unique,
                split='development' if row['seed']==21301 else 'train'))
            for candidate in unique:
                for rate in (.8,1.2):
                    plan=deepcopy(protocol['plan']);plan.pop('checkpoint_steps',None)
                    if batch=='public':
                        plan['continuation'].update(reserve_clock='legacy',recovery_curves=False,
                            recovery_origin=False,absolute_reserve=False,prediction_model='history')
                    plan.update(resume_checkpoint=str(checkpoint_source/f'{checkpoint_label}_step{step}.pkl.gz'),
                        audit_windows=[],branch_override=dict(step=step,candidate=candidate),
                        branch_future=dict(onset_s=step*.02,rate=rate),interaction_branch=dict(start_step=step))
                    label=f'{family}_a{candidate}_future{int(rate*10)}'
                    case=dict(seed=row['seed'],spec=row['spec'])
                    jobs.append(job(folder,label,'cost_only',plan,case,video=False))
    manifest=dict(families=families,jobs=[dict(label=j[1],case=j[3],seed=j[4],plan=j[5]) for j in jobs],
        followup_policy='retained public baseline' if batch=='public' else 'experimental arrival-hold public contract',
        teacher='full physical closed loop until both obstacle tails clear with a feasible successor, first contact, or deadline',
        future='same observable prefix; smooth environment-only clock-rate continuations .8 and 1.2; no phase/time-table inputs',
        grouping='all actions/futures from one source scenario remain together; 21301 development, 29121/29122 train',
        censoring='unfinished safe branches are right-censored, never assigned fabricated short failure times')
    write_json(folder/'protocol.json',manifest)
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(navigate,jobs):
            rows.append(row);write_json(folder/'episodes.json',rows)


def histories(records,kind):
    model=ActionValue(kind)
    if model.core is not None:
        old=torch.load(OLD/'training'/f'decision_{kind}.pt',weights_only=True,map_location='cpu')
        model.core.load_state_dict({k.removeprefix('core.'):v for k,v in old.items() if k.startswith('core.')})
    state=model.initial(1)
    with torch.no_grad():
        for record in records:
            features=torch.tensor([record['features']],dtype=torch.float32)
            distance=torch.tensor([record['geometry_distance']],dtype=torch.float32)
            valid=(torch.arange(12)<record['valid_count'])[None].float()
            _,state,internal=model.step(features,state,distance,record['dt_s'],valid)
    return model,{k:v.numpy() for k,v in internal.items() if k in ('H','P')}


def train(batch='action'):
    started=time.perf_counter();torch.set_num_threads(1)
    folder=ROOT/f'{batch}_training';folder.mkdir(exist_ok=False)
    source=ROOT/f'{batch}_branches';protocol=json.loads((source/'protocol.json').read_text())
    rows=json.loads((source/'episodes.json').read_text())
    families={f['family']:f for f in protocol['families']}
    samples=[];cache={};models={};kinds=('evidence','feedforward','single','split')
    write_json(folder/'protocol.json',dict(models=kinds,epochs=160,learning_rate=.01,weight_decay=.02,
        seed=31207,checkpoint='minimum grouped development likelihood every 20 epochs; same budget for every model',
        history='frozen previous single/split encoders; ordinary evidence EMA and nonrecursive readout use identical causal features',
        head='shared 24-unit tanh head; separate completion probability and duration; fixed .25 mixed-cost preference budget',
        inputs=ACTION_FEATURES,groups=protocol['families']))
    for row in rows:
        label=row['method'];family=label.split('_a')[0];f=families[family]
        candidate=int(label.split('_a')[1].split('_')[0])
        trace=json.loads(Path(row['intent']['trace']).read_text())
        end=next(i for i,r in enumerate(trace) if abs(r['time_s']-f['step']*.02)<1e-7)
        record=trace[end]
        outcome=dict(row['interaction_outcome'])
        physical=np.load(row['source']);suffix=physical['time']>=f['step']*.02-1e-9
        # The same episode criteria, including the existing 5 cm clearance and
        # .35 rad tilt limits. A conservative envelope violation is not contact.
        if outcome['status']!='contact' and ((physical['clearance'][suffix]<.05).any() or (physical['tilt'][suffix]>.35).any()):
            outcome['status']='safety_violation'
        item=dict(family=family,candidate=candidate,future=row['branch_future']['rate'],
            split=f['split'],outcome=outcome,source=row['source'],
            handoff=record['retained_route_handoff'],features={})
        for kind in kinds:
            key=(family,kind)
            if key not in cache:
                model,internal=histories(trace[:end+1],kind);cache[key]=internal;models[kind]=model
            # Every future in a family has exactly the same branch-time input.
            matrix=with_history(np.asarray(record['action_features']),np.asarray(record['identities']),cache[key])
            item['features'][kind]=matrix[candidate].tolist()
        samples.append(item)
    write_json(folder/'samples.json',samples)
    split=np.array([s['split']=='train' for s in samples]);dev=~split
    if not split.any() or not dev.any():raise ValueError('Need distinct source scenarios for train and development')
    status=np.array([s['outcome']['status'] for s in samples]);duration=np.array([s['outcome']['duration_s'] for s in samples])
    target=torch.tensor((status=='complete').astype(np.float32));known=torch.tensor(status!='censored')
    exact=torch.tensor(status=='complete');censored=torch.tensor(status=='censored');seconds=torch.tensor(duration,dtype=torch.float32)
    def loss(model,x,indices):
        p,t=model.read(x)
        return outcome_loss(p,t,status,duration,indices)
    report={}
    for kind in kinds:
        torch.manual_seed(31207)
        model=ActionValue(kind)
        if model.core is not None:model.core.load_state_dict(models[kind].core.state_dict())
        x=torch.tensor([s['features'][kind] for s in samples],dtype=torch.float32)
        with torch.no_grad():model.mean.copy_(x[split].mean(0));model.scale.copy_(x[split].std(0).clamp_min(.1))
        optimizer=torch.optim.AdamW(model.head.parameters(),lr=.01,weight_decay=.02)
        best=float('inf');curve=[]
        for epoch in range(1,161):
            optimizer.zero_grad();training=loss(model,x,split);training.backward();optimizer.step()
            if epoch%20==0:
                with torch.no_grad():development=float(loss(model,x,dev))
                curve.append(dict(epoch=epoch,train=float(training.detach()),development=development))
                if development<best:
                    best=development;torch.save(model.state_dict(),folder/f'action_{kind}.pt');selected=epoch
        model.load_state_dict(torch.load(folder/f'action_{kind}.pt',weights_only=True))
        with torch.no_grad():p,t=model.read(x)
        report[kind]=dict(selected_epoch=selected,development_loss=best,curve=curve,budget=model.budget(),
            development_brier=float(((p[dev&known.numpy()]-target[dev&known.numpy()])**2).mean()) if (dev&known.numpy()).any() else None,
            predictions=[dict(family=s['family'],candidate=s['candidate'],future=s['future'],split=s['split'],
                observed=s['outcome'],probability=float(p[i]),seconds=float(t[i])) for i,s in enumerate(samples)])
    write_json(folder/'results.json',dict(models=report,samples=len(samples),
        outcomes={s:int((status==s).sum()) for s in np.unique(status)},
        completion_time_identified=bool(((status=='complete')&split).any()),
        limitation='Without completed training branches, times have only censoring lower bounds; this is not a calibrated completion-value estimate.',
        gradient_updates=160*len(kinds),wall_seconds=time.perf_counter()-started,
        currency_cost=None,external_pretraining='reused Go2-W policy and prior memory encoders; historical costs unchanged/unknown'))
    print({k:(v['selected_epoch'],v['development_loss'],v['development_brier']) for k,v in report.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['branches','train'])
    parser.add_argument('--source',default='origin_fix');parser.add_argument('--batch',default='action')
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();ROOT=args.root
    branches(args.source,args.batch) if args.stage=='branches' else train(args.batch)
