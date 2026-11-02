"""Prepare, verify, and execute the frozen normal-learning/adaptation experiment."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import numpy as np

from learnable_data import ROOT, NAMES, SEEDS, prepare, load_data, write_csv, write_json


def synchronize(device):
    if str(device).startswith('cuda'):
        import torch
        torch.cuda.synchronize()


def evaluate(model, data, device):
    import torch
    import torch.nn.functional as F
    model.eval()
    x, y = data[:2]
    probabilities, total_loss = [], 0.
    with torch.no_grad():
        for start in range(0, len(x), 64):
            a = torch.as_tensor(x[start:start+64], device=device)
            b = torch.as_tensor(y[start:start+64], device=device)
            logits = model(a)
            total_loss += F.cross_entropy(logits, b, reduction='sum').item()
            probabilities.append(logits.softmax(dim=-1).cpu().numpy())
    p = np.concatenate(probabilities)
    return total_loss / len(x), float((p.argmax(1) == y).mean()), p


def update(model, optimizer, x, y, device):
    import torch
    import torch.nn.functional as F
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(torch.as_tensor(x, device=device))
    loss = F.cross_entropy(logits, torch.as_tensor(y, device=device))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    if not torch.isfinite(loss) or not torch.isfinite(norm):
        raise FloatingPointError('nonfinite training loss or gradient')
    optimizer.step()
    return float(loss.detach())


def pilot(out, device):
    import torch
    from learnable_models import make_model, parameter_count, SparseProduct, SparseRate
    data = load_data(out, 'train')
    ids, data_checks = [], {}
    for split in ['train','validation','clean_test','D1_pool','D1_test','D2_pool','D2_test']:
        with np.load(out / f'datasets/{split}.npz') as d:
            ids.extend(d['scene_id'].tolist())
            c = d['clearance']
            assert np.all(c[np.arange(len(c)),d['y']] >= .08)
            assert np.all(c[np.arange(len(c)),1-d['y']] <= 0)
            assert np.isfinite(d['x']).all() and d['x'].shape[1:] == (40,32)
    data_checks['disjoint_scene_ids'] = len(ids)==len(set(ids))
    cat = json.loads((out / 'graph_catalog.json').read_text(encoding='utf-8'))
    for p in range(4):
        assert set(np.array(cat['feature_columns'])[sum(len(v) for v in list(cat['ports'].values())[:p]):
                    sum(len(v) for v in list(cat['ports'].values())[:p+1])]) == set(range(8*p,8*p+8))
    data_checks['distinct_sector_coverage'] = True
    for damage, split in [('D1','D1_pool'),('D2','D2_pool')]:
        clean_x = load_data(out,split)[0]
        damaged_x = load_data(out,split,damage)[0]
        cols=np.asarray(cat['feature_columns'])
        lost=np.isin(cols,np.arange(0,16,2)+(0 if damage=='D1' else 16))
        assert np.all(damaged_x[:,:,lost]==0) and np.array_equal(damaged_x[:,:,~lost],clean_x[:,:,~lost])
    data_checks['whole_sector_damage_and_unchanged_survivors'] = True
    assert all(data_checks.values())
    rows = []
    for name in NAMES:
        model = make_model(out, name, 991, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
        # One warmup/update then two timed updates; these weights are discarded.
        update(model, optimizer, data[0][:32], data[1][:32], device)
        synchronize(device)
        start = time.perf_counter()
        for _ in range(2):
            loss = update(model, optimizer, data[0][:32], data[1][:32], device)
        synchronize(device)
        seconds = (time.perf_counter() - start) / 2
        grads = {key: float(p.grad.abs().max()) for key,p in model.named_parameters() if p.grad is not None}
        assert all(np.isfinite(list(grads.values()))) and all(p.grad is not None for p in model.parameters())
        model.eval()
        with torch.no_grad():
            one = model(torch.as_tensor(data[0][:2], device=device)).cpu().numpy()
            two = model(torch.as_tensor(data[0][:2], device=device)).cpu().numpy()
        assert np.allclose(one, two, rtol=1e-5, atol=1e-6)
        row = dict(model=name, parameters=parameter_count(model), batch32_update_s=seconds,
                   final_pilot_loss=loss, gradient_max=grads, state_reset=True,
                   repeat_max_abs=float(np.abs(one-two).max()))
        rows.append(row)
        print('pilot', name, 'params', row['parameters'], 's/batch', round(seconds,4), flush=True)
        del model, optimizer
    # Small graph verifies values and state derivatives against an independent dense expression.
    graph = dict(body_id=np.arange(4), pre=np.array([0,1,2,3,0]), post=np.array([1,2,3,0,2]),
                 raw_count=np.ones(5), sign=np.array([1.,-1.,1.,1.]))
    small = SparseRate(graph, np.array([0]), np.array([2,3])).to(device).double()
    state = torch.randn(3,4,device=device,dtype=torch.float64,requires_grad=True)
    values = torch.randn(5,device=device,dtype=torch.float64,requires_grad=True)
    actual = SparseProduct.apply(values,state,small)
    post = torch.repeat_interleave(torch.arange(4,device=device),small.crow[1:]-small.crow[:-1])
    dense = torch.zeros(4,4,device=device,dtype=torch.float64).index_put((post,small.col),values)
    expected = state @ dense.T
    probe = torch.randn_like(actual)
    ga = torch.autograd.grad((actual*probe).sum(),(values,state),retain_graph=True)
    ge = torch.autograd.grad((expected*probe).sum(),(values,state))
    checks = dict(sparse_forward=bool(torch.allclose(actual,expected,atol=1e-10)),
                  sparse_edge_gradient=bool(torch.allclose(ga[0],ge[0],atol=1e-10)),
                  sparse_state_gradient=bool(torch.allclose(ga[1],ge[1],atol=1e-10)))
    assert all(checks.values())
    config=json.loads((out/'model_config.json').read_text(encoding='utf-8'))
    config['actual_trainable_parameters']={r['model']:r['parameters'] for r in rows}
    config['runtime_torch_version']=torch.__version__
    config['runtime_device']=str(device)
    config['runtime_cuda_version']=torch.version.cuda
    config['runtime_python']=sys.executable
    write_json(out/'model_config.json',config)
    write_json(out / 'numerical_pilot.json', dict(device=str(device), models=rows, checks=checks, data_checks=data_checks,
        scientific_use=False, torch_version=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if str(device).startswith('cuda') else None,
        estimated_candidate_training_hours=sum(r['batch32_update_s'] * 128 * 20 * 3 * 2 for r in rows) / 3600))
    print('pilot complete; not used for scientific model selection', flush=True)


def train_candidate(out, name, seed, lr, device, train, validation, test):
    import torch
    from learnable_models import make_model, parameter_count
    tag = f'{name}_{seed}_lr{lr}'
    record_file = out / f'runs/{tag}.json'
    if record_file.exists():
        return json.loads(record_file.read_text())
    model = make_model(out, name, seed, device)
    if (name == 'O' or name.startswith('R')) and str(device).startswith('cuda'):
        example=torch.as_tensor(train[0][:32],device=device)
        model=torch.cuda.make_graphed_callables(model,(example,))
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001)
    best_loss, best, curves, best_step = float('inf'), None, [], 0
    elapsed, seen, test_predictions = 0., 0, {}
    rng = np.random.default_rng(seed + 8000)
    resume_file=out / f'checkpoints/{tag}_resume.pt'
    start_epoch=1
    if resume_file.exists():
        saved=torch.load(resume_file,map_location='cpu',weights_only=True)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        best_loss,best_step,best=saved['best_loss'],saved['best_step'],saved['best']
        curves,elapsed,seen=saved['curves'],saved['elapsed'],saved['seen']
        test_predictions={k:v.numpy() for k,v in saved['predictions'].items()}
        rng.bit_generator.state=saved['rng']
        start_epoch=saved['epoch']+1
    started = time.perf_counter()
    for epoch in range(start_epoch,21):
        order = rng.permutation(len(train[0]))
        synchronize(device)
        tick = time.perf_counter()
        train_losses = []
        for start in range(0,len(order),32):
            ids = order[start:start+32]
            train_losses.append(update(model,optimizer,train[0][ids],train[1][ids],device))
            seen += len(ids)
            if (epoch == 1 and seen in [128,256,512,1024,2048]) or start + 32 >= len(order):
                synchronize(device)
                elapsed += time.perf_counter()-tick
                vl, va, _ = evaluate(model,validation,device)
                _, ta, prob = evaluate(model,test,device)
                if vl < best_loss:
                    best_loss, best_step = vl, seen
                    best = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                row = dict(model=name,seed=seed,learning_rate=lr,epoch=epoch,
                           samples_seen=seen,distinct_scenes=min(seen,4096),train_loss=float(np.mean(train_losses)),
                           validation_loss=vl,validation_accuracy=va,test_success=ta,
                           parameters=parameter_count(model),training_seconds=elapsed)
                curves.append(row)
                test_predictions[str(seen)] = prob.astype(np.float32)
                write_csv(out / f'runs/{tag}_curve.csv',curves)
                print(name,seed,lr,'epoch',epoch,'seen',seen,'val',round(vl,4),'test',round(ta,4),flush=True)
                synchronize(device)
                tick = time.perf_counter()
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),best_loss=best_loss,
                        best_step=best_step,best=best,curves=curves,elapsed=elapsed,seen=seen,
                        predictions={k:torch.from_numpy(v) for k,v in test_predictions.items()},
                        rng=rng.bit_generator.state,epoch=epoch),resume_file)
    torch.save(best,out / f'checkpoints/{tag}.pt')
    np.savez_compressed(out / f'predictions/{tag}_learning.npz',**test_predictions)
    record = dict(model=name,seed=seed,learning_rate=lr,best_validation_loss=best_loss,
                  best_samples_seen=best_step,training_seconds=elapsed,
                  candidate_wall_seconds=time.perf_counter()-started if start_epoch==1 else None,
                  resumed_from_epoch=start_epoch-1,parameters=parameter_count(model),
                  backend='fixed CSR CUDA replay' if name=='O' or name.startswith('R') else 'native PyTorch',
                  hidden_size=getattr(model,'hidden_size',None),epochs_completed=20,
                  checkpoint=f'checkpoints/{tag}.pt',curve=f'runs/{tag}_curve.csv')
    write_json(record_file,record)
    resume_file.unlink()
    return record


def adapt(out,name,seed,chosen,device):
    import torch
    from learnable_models import make_model
    tag = f'{name}_{seed}'
    model = make_model(out,name,seed,device)
    state = torch.load(out / chosen['checkpoint'],map_location=device,weights_only=True)
    model.load_state_dict(state)
    clean = load_data(out,'clean_test')
    _,clean_acc,p = evaluate(model,clean,device)
    np.savez_compressed(out / f'predictions/{tag}_clean.npz',probabilities=p)
    model.eval()
    x = torch.as_tensor(clean[0][:1],device=device)
    with torch.no_grad():
        for _ in range(3): model(x)
        synchronize(device)
        tick=time.perf_counter()
        for _ in range(10): model(x)
        synchronize(device)
    trial_ms=(time.perf_counter()-tick)*100
    results=[]
    for damage in ['D1','D2']:
        pool=load_data(out,f'{damage}_pool',damage)
        test=load_data(out,f'{damage}_test',damage)
        for budget in [0,16,64,256]:
            model.load_state_dict(state)
            synchronize(device)
            tick=time.perf_counter()
            if budget:
                # Collect binary feedback once under the damaged normal checkpoint.
                _,_,action_p=evaluate(model,(pool[0][:budget],pool[1][:budget]),device)
                actions=action_p.argmax(1)
                feedback=actions==pool[1][:budget]
                labels=np.where(feedback,actions,1-actions)
                assert np.array_equal(labels,pool[1][:budget])
                write_csv(out / f'runs/{tag}_{damage}_{budget}_feedback.csv',[
                    dict(scene_id=int(s),action=int(a),correct=int(c),inferred_target=int(y))
                    for s,a,c,y in zip(pool[2][:budget],actions,feedback,labels)])
                optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
                rng=np.random.default_rng(seed+9000)
                order=np.empty(0,dtype=int)
                for step in range(32):
                    if len(order)==0: order=rng.permutation(budget)
                    ids,order=order[:32],order[32:]
                    update(model,optimizer,pool[0][ids],labels[ids],device)
                del optimizer
                torch.save(model.state_dict(),out / f'checkpoints/{tag}_{damage}_{budget}.pt')
            synchronize(device)
            adapt_seconds=time.perf_counter()-tick if budget else 0.
            loss,acc,prob=evaluate(model,test,device)
            np.savez_compressed(out / f'predictions/{tag}_{damage}_{budget}.npz',probabilities=prob)
            row=dict(model=name,seed=seed,damage=damage,budget=budget,test_success=acc,
                     test_loss=loss,adaptation_seconds=adapt_seconds,gradient_updates=32 if budget else 0)
            results.append(row)
            print('adapt',name,seed,damage,budget,round(acc,4),flush=True)
    return dict(model=name,seed=seed,chosen=chosen,clean_success=clean_acc,adaptation=results,
                inference_trial_ms=trial_ms,inference_step_ms=trial_ms/40)


def execute(out,device,only=None):
    train,validation,test=[load_data(out,s) for s in ['train','validation','clean_test']]
    # Round-robin seeds: preserve balanced coverage if hardware execution is interrupted.
    planned=[(name,seed) for seed in SEEDS for name in NAMES]
    if only: planned=[(name,seed) for name,seed in planned if name in only]
    for name,seed in planned:
        complete=out / f'runs/{name}_{seed}_complete.json'
        if complete.exists(): continue
        candidates=[train_candidate(out,name,seed,lr,device,train,validation,test) for lr in [.0003,.001]]
        chosen=min(candidates,key=lambda r:(r['best_validation_loss'],r['learning_rate']))
        result=adapt(out,name,seed,chosen,device)
        result['candidates']=candidates
        write_json(complete,result)
        completed=[p.stem.replace('_complete','') for p in sorted((out / 'runs').glob('*_complete.json'))]
        write_json(out / 'execution_status.json',dict(status='complete' if len(completed)==36 else 'running',
            completed_runs=len(completed),planned_runs=36,completed=completed,
            remaining=[f'{n}_{s}' for s in SEEDS for n in NAMES if f'{n}_{s}' not in completed]))
    print('execution pass complete',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','pilot','run'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--models',nargs='+')
    args=parser.parse_args()
    out=args.output.resolve()
    if args.command=='prepare':
        prepare(out)
        return
    import torch
    torch.set_num_threads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device',device,flush=True)
    for path in sorted((ROOT/'analysis').glob('learnable_*.py')):
        shutil.copyfile(path,out/'source'/path.name)
    if args.command=='pilot': pilot(out,device)
    else:
        execute(out,device,args.models)
        from learnable_analyze import analyze
        analyze(out)


if __name__=='__main__': main()
