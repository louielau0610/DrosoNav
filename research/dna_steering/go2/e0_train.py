"""Matched E0 supervised training, common DAgger data and real-physics ES."""
import copy
import json
import os
import re
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from .control import Go2Plant, ReferencePolicy
from .e0_world import NumpyPolicy, rollout, worlds, confirmation_worlds, DURATION
from .e0_models import METHODS, CORE_METHODS, model_for, tensor_data, training_loss, weights_numpy

DATA_KEYS=('global_obs','local_obs','teacher','teacher_history','behavior_history','raw_activity',
           'applied_activity','filtered_before','filtered_after','cosine_pair','ramp','valid',
           'body','joints','joint_velocity','torque','qref','contact','normal_force','positive_work')
from .e0_workers import run_collection, closed_loop_fit, confirm_fit


def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')




def portable_weights(model, index):
    return {name:value.detach().cpu() for name,value in model.single_weights(index).items()}




def collect_reference(out, workers):
    cases=json.loads((out/'train_worlds.json').read_text(encoding='utf-8'))
    (out/'data').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(run_collection,[(str(out),'reference',case,'reference',0,None) for case in cases]))
    save(out/'reference_collection.json',rows)
    return rows


def load_corpus(out, max_dagger_stage=None):
    arrays={k:[] for k in DATA_KEYS};files=[]
    for path in sorted((out/'data').glob('*.npz')):
        if max_dagger_stage is not None and path.name.startswith('dagger'):
            stage=int(path.name.split('_')[0].removeprefix('dagger'))
            if stage>max_dagger_stage:continue
        with np.load(path) as z:
            for k in DATA_KEYS:arrays[k].append(z[k])
        files.append(path.name)
    raw={k:np.stack(v) for k,v in arrays.items()}
    return raw,raw['valid'].sum(1).astype(int),files


def seed_corpora(files,seeds):
    """Share adaptive data across methods within a seed, never across seeds."""
    return {seed:np.asarray([i for i,name in enumerate(files) if name.startswith('reference_')
        or int(re.search(r'_(\d+)_e0_',name).group(1))==seed]) for seed in seeds}


def supervised(out, methods, seeds, updates, workers, device='cuda', dagger=True, resume_at=0):
    torch.set_num_threads(1)
    start=time.perf_counter()
    stages=[updates//3,2*updates//3,updates]
    models={method:model_for(method,seeds,device) for method in methods}
    optimizers={method:torch.optim.Adam(models[method].parameters(),lr=.003) for method in methods}
    histories={method:[] for method in methods};collections=[];previous=resume_at;timings=[]
    if resume_at:
        timings=json.loads((out/'supervised_timings.json').read_text())
        collections=json.loads((out/'dagger_collection.json').read_text())
        for method in methods:
            saved=[torch.load(out/'models'/method/str(s)/f'supervised_{resume_at}.pt',weights_only=True,map_location=device) for s in seeds]
            models[method].load_state_dict({name:torch.cat([v['weights'][name] for v in saved],0) for name in saved[0]['weights']})
            optimizers[method].load_state_dict(saved[0]['optimizer'])
            histories[method]=pd.read_csv(out/'models'/method/'supervised_history.csv').to_dict('records')
    stages=[stage for stage in stages if stage>resume_at]
    for stage in stages:
        raw,lengths,files=load_corpus(out)
        eligible=seed_corpora(files,seeds)
        data=tensor_data(raw,device)
        for method in methods:
            model=models[method];optimizer=optimizers[method]
            tick=time.perf_counter()
            for step in range(previous+1,stage+1):
                loss=training_loss(model,data,lengths,method,step,eligible=eligible)
                optimizer.zero_grad(set_to_none=True);loss.sum().backward();model.clip_gradients();optimizer.step()
                if step==previous+1 or step%100==0 or step==stage:
                    values=loss.detach().cpu().tolist()
                    for seed,value in zip(seeds,values):histories[method].append(dict(update=step,seed=seed,training_loss=value,corpus_episodes=len(files)))
            if device=='cuda':torch.cuda.synchronize()
            timings.append(dict(method=method,stage=stage,updates=stage-previous,seconds=time.perf_counter()-tick))
            save(out/'supervised_timings.json',timings)
            for index,seed in enumerate(seeds):
                dest=out/'models'/method/str(seed);dest.mkdir(parents=True,exist_ok=True)
                # Full batched optimizer is intentionally preserved, including seed axes.
                torch.save(dict(weights=portable_weights(model,index),optimizer=optimizer.state_dict(),
                    optimizer_seed_axis=seeds,selected_seed=seed,updates=stage,method=method,
                    elapsed_seconds=time.perf_counter()-start),dest/f'supervised_{stage}.pt')
            pd.DataFrame(histories[method]).to_csv(out/'models'/method/'supervised_history.csv',index=False)
            print(f'E0 supervised {out.name}/{method} {stage}/{updates}: loss={np.mean(values):.6f}, {time.perf_counter()-tick:.1f}s',flush=True)
        del data
        if device=='cuda':torch.cuda.empty_cache()
        if dagger and stage!=updates:
            cases=json.loads((out/'train_worlds.json').read_text(encoding='utf-8'))
            chosen=[cases[(stage//(updates//3)+j*7)%len(cases)] for j in range(2)]
            tasks=[]
            for method in methods:
                for index,seed in enumerate(seeds):
                    weights=weights_numpy(models[method].single_weights(index))
                    for case in chosen:tasks.append((str(out),f'dagger{stage}',case,method,seed,weights))
            with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(run_collection,tasks))
            collections.extend(rows);save(out/'dagger_collection.json',collections)
            print(f'E0 DAgger {stage}: {len(rows)} physical episodes; methods share only within each seed.',flush=True)
        previous=stage
    save(out/'supervised_complete.json',dict(methods=methods,seeds=seeds,updates_per_fit=updates,
        adam_calls_per_method=updates,device=device,elapsed_wall_seconds=time.perf_counter()-start,
        dagger_episodes=len(collections),dagger_teacher_queries=sum(r['teacher_queries'] for r in collections),
        independent_seed_data=True,episodes_available_per_seed={str(s):len(v) for s,v in eligible.items()},
        supervision='Causal recorded physical sequences; self-generated neural history; shadow execution filter. Actual bodies are executed in DAgger and ES.'))


def compute_matched_original(out,seeds,updates,device='cuda'):
    """Spend the repaired arm's measured supervised time on the old recipe."""
    torch.set_num_threads(1)
    timings=json.loads((out/'supervised_timings.json').read_text())
    target=sum(r['seconds'] for r in timings if r['method']=='functional_repaired')
    spent=sum(r['seconds'] for r in timings if r['method']=='functional_original')
    method='functional_compute_matched';model=model_for(method,seeds,device)
    saved=[torch.load(out/'models/functional_original'/str(s)/f'supervised_{updates}.pt',weights_only=True,map_location=device) for s in seeds]
    model.load_state_dict({name:torch.cat([v['weights'][name] for v in saved],0) for name in saved[0]['weights']})
    opt=torch.optim.Adam(model.parameters(),lr=.003);opt.load_state_dict(saved[0]['optimizer'])
    raw,lengths,files=load_corpus(out);data=tensor_data(raw,device)
    eligible=seed_corpora(files,seeds)
    start=time.perf_counter();step=updates;history=[]
    while spent+time.perf_counter()-start<target:
        for _ in range(100):
            step+=1;loss=training_loss(model,data,lengths,method,step,eligible=eligible)
            opt.zero_grad(set_to_none=True);loss.sum().backward();model.clip_gradients();opt.step()
        if device=='cuda':torch.cuda.synchronize()
        for seed,value in zip(seeds,loss.detach().cpu().tolist()):history.append(dict(seed=seed,update=step,training_loss=value,elapsed=spent+time.perf_counter()-start))
    for index,seed in enumerate(seeds):
        dest=out/'models'/method/str(seed);dest.mkdir(parents=True,exist_ok=True)
        torch.save(dict(weights=portable_weights(model,index),optimizer=opt.state_dict(),optimizer_seed_axis=seeds,
            selected_seed=seed,updates=step,method=method),dest/f'supervised_{updates}.pt')
    pd.DataFrame(history).to_csv(out/'models'/method/'supervised_history.csv',index=False)
    save(out/'compute_matched_supervision.json',dict(method=method,seeds=seeds,actual_updates=step,
        repaired_measured_seconds=target,old_initial_seconds=spent,topup_seconds=time.perf_counter()-start,
        corpus_episodes=len(files),budget_file_label=updates,
        note='Same physical-interaction budget; extra old-recipe gradient steps reuse the final common corpus.'))
    print(f'E0 compute-matched old recipe: {step} actual updates, {spent+time.perf_counter()-start:.1f}s',flush=True)


def fit_ablations(out, methods, seeds, updates, device='cuda'):
    """Replay exactly the core methods' shared corpus curriculum."""
    torch.set_num_threads(1)
    rows=[]
    for method in methods:
        start=time.perf_counter();model=model_for(method,seeds,device);opt=torch.optim.Adam(model.parameters(),lr=.003)
        previous=0
        for stage in (updates//3,2*updates//3,updates):
            raw,lengths,files=load_corpus(out,max_dagger_stage=previous);data=tensor_data(raw,device)
            eligible=seed_corpora(files,seeds)
            for step in range(previous+1,stage+1):
                loss=training_loss(model,data,lengths,method,step,eligible=eligible)
                opt.zero_grad(set_to_none=True);loss.sum().backward();model.clip_gradients();opt.step()
                if step%100==0 or step==1:
                    for seed,value in zip(seeds,loss.detach().cpu().tolist()):rows.append(dict(method=method,seed=seed,update=step,training_loss=value,corpus_episodes=len(files)))
            previous=stage
            del data
        for index,seed in enumerate(seeds):
            dest=out/'models'/method/str(seed);dest.mkdir(parents=True,exist_ok=True)
            torch.save(dict(weights=portable_weights(model,index),optimizer=opt.state_dict(),optimizer_seed_axis=seeds,
                selected_seed=seed,updates=updates,method=method),dest/f'supervised_{updates}.pt')
        pd.DataFrame([r for r in rows if r['method']==method]).to_csv(out/'models'/method/'supervised_history.csv',index=False)
        print(f'E0 ablation supervised {method}: {updates} updates, {time.perf_counter()-start:.1f}s',flush=True)
    save(out/'ablations_supervised.json',dict(methods=methods,seeds=seeds,updates=updates,
        corpus_episodes=len(files),data_timing='Same initial corpus and same DAgger release times as the core methods.'))










def search(out,methods,seeds,rounds,updates,workers,directions=4,resume_at=0):
    start=time.perf_counter()
    tasks=[]
    for method in methods:
        for seed in seeds:
            payload=torch.load(out/'models'/method/str(seed)/f'supervised_{updates}.pt',map_location='cpu',weights_only=True)
            tasks.append((str(out),method,seed,rounds,updates,directions,weights_numpy(payload['weights']),payload['updates'],resume_at))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(closed_loop_fit,tasks))
    # Only the parent imports Torch; physical workers preserve exact NumPy states.
    for method in methods:
        for seed in seeds:
            for path in (out/'models'/method/str(seed)).glob('closed_*.npz'):
                with np.load(path) as z:
                    payload=json.loads(str(z['meta']))
                    payload.update(weights={k[2:]:torch.tensor(z[k]) for k in z.files if k.startswith('w_')},
                        last_weights={k[5:]:torch.tensor(z[k]) for k in z.files if k.startswith('last_') and k not in ('last_m','last_v')},
                        optimizer=dict(m=torch.tensor(z['opt_m']),v=torch.tensor(z['opt_v']),step=payload['selected_round']),
                        last_optimizer=dict(m=torch.tensor(z['last_m']),v=torch.tensor(z['last_v']),step=payload['budget_rounds']))
                torch.save(payload,path.with_suffix('.pt'))
    save(out/'closed_loop_complete.json',dict(fits=rows,rounds=rounds,workers=workers,elapsed_wall_seconds=time.perf_counter()-start))




def confirm(out,methods,seeds,budgets,workers):
    for method in methods:
        for seed in seeds:json.loads((out/'models'/method/str(seed)/'complete.json').read_text())
    save(out/'frozen.json',dict(methods=methods,seeds=seeds,budgets=budgets,test_not_generated=True))
    dest=out/'confirmation';dest.mkdir(exist_ok=False);(dest/'trajectories').mkdir()
    save(dest/'worlds.json',confirmation_worlds())
    start=time.perf_counter()
    tasks=[]
    for method in methods:
        for seed in seeds:
            weights={budget:weights_numpy(torch.load(out/'models'/method/str(seed)/f'closed_{budget}.pt',map_location='cpu',weights_only=True)['weights']) for budget in budgets}
            tasks.append((str(out),method,seed,budgets,weights))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[r for bundle in pool.map(confirm_fit,tasks) for r in bundle]
    pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
    save(dest/'complete.json',dict(methods=methods,seeds=seeds,budgets=budgets,independent_base_worlds=10,
        paired_scenarios=160,episodes=len(rows),physical_steps=sum(r['physical_steps'] for r in rows),
        elapsed_wall_seconds=time.perf_counter()-start,opened=True,no_post_test_selection=True))
