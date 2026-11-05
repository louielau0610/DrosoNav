"""Light CPU workers for E0; no Torch/CUDA import in physics processes."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from .control import Go2Plant, ReferencePolicy
from .e0_world import NumpyPolicy, rollout, TrainingReference

PLANT = None


from .e0_config import METHODS
KINDS = {m:v[0] for m,v in METHODS.items()}

DATA_KEYS=('global_obs','local_obs','teacher','teacher_history','behavior_history','raw_activity',
           'applied_activity','filtered_before','filtered_after','cosine_pair','ramp','valid',
           'body','joints','joint_velocity','torque','qref','contact','normal_force','positive_work')

def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def cached_plant():
    global PLANT
    if PLANT is None:PLANT=Go2Plant()
    return PLANT

def run_collection(args):
    out, label, case, method, seed, weights = args
    actor=ReferencePolicy() if method=='reference' else NumpyPolicy(KINDS[method],weights)
    metric,trace=rollout(actor,case,plant=cached_plant(),collect=True)
    path=Path(out)/'data'/f'{label}_{method}_{seed}_{case["id"]}.npz'
    np.savez_compressed(path,**{k:trace[k].astype(np.float32) for k in DATA_KEYS},
        time=trace['time'],sample_time=trace['sample_time'],body_before=trace['body_before'],
        error=trace['error'],speed_error=trace['speed_error'],
        resolved_events=np.asarray(json.dumps(trace['resolved_events'])))
    return dict(path=path.name,case_id=case['id'],method=method,seed=seed,stage=label,**metric)

def flatten(weights):
    names=list(weights);shapes={k:weights[k].shape for k in names}
    return np.concatenate([weights[k].ravel() for k in names]).astype(np.float64),names,shapes

def unflatten(vector,names,shapes):
    weights={};start=0
    for name in names:
        size=int(np.prod(shapes[name]));weights[name]=vector[start:start+size].reshape(shapes[name]).astype(np.float32);start+=size
    return weights

def cost_cases(kind, weights, cases):
    rows=[]
    for case in cases:
        actor=NumpyPolicy(kind,weights);metric,_=rollout(actor,case,plant=cached_plant(),collect=False)
        rows.append(dict(case_id=case['id'],**metric))
    return float(np.mean([r['task_cost'] for r in rows])),rows

def closed_loop_fit(args):
    out,method,seed,rounds,supervised_updates,directions,weights,actual_updates,*resume=args;out=Path(out)
    resume_at=resume[0] if resume else 0
    start=time.perf_counter();dest=out/'models'/method/str(seed)
    kind=KINDS[method]
    vector,names,shapes=flatten(weights);m=np.zeros_like(vector);v=np.zeros_like(vector)
    train=json.loads((out/'train_worlds.json').read_text(encoding='utf-8'))
    dev=json.loads((out/'dev_worlds.json').read_text(encoding='utf-8'))
    if resume_at:best,dev_rows=float('inf'),[]
    else:best,dev_rows=cost_cases(kind,weights,dev)
    best_vector=vector.copy();best_step=0
    all_rows=[dict(stage='development',round=0,**r) for r in dev_rows]
    history=[dict(round=0,dev_cost=best,best_dev=best,elapsed=time.perf_counter()-start)]
    best_optimizer=dict(m=m.copy(),v=v.copy(),step=0)
    prior_seconds=0.
    if resume_at:
        with np.load(dest/f'closed_{resume_at}.npz') as z:
            meta=json.loads(str(z['meta']))
            best_vector=flatten({name:z['w_'+name] for name in names})[0]
            vector=flatten({name:z['last_'+name] for name in names})[0]
            m=z['last_m'].copy();v=z['last_v'].copy()
            best=meta['best_dev_cost'];best_step=meta['selected_round']
            best_optimizer=dict(m=z['opt_m'].copy(),v=z['opt_v'].copy(),step=best_step)
            prior_seconds=meta['elapsed_seconds']
        all_rows=pd.read_csv(dest/'physical_training.csv').to_dict('records')
        history=pd.read_csv(dest/'closed_history.csv').to_dict('records')
    def checkpoint(step):
        payload=dict(weights={k:np.asarray(x) for k,x in unflatten(best_vector,names,shapes).items()},
            last_weights={k:np.asarray(x) for k,x in unflatten(vector,names,shapes).items()},
            optimizer={k:np.asarray(x) if isinstance(x,np.ndarray) else x for k,x in best_optimizer.items()},
            last_optimizer=dict(m=np.asarray(m),v=np.asarray(v),step=step),method=method,seed=seed,
            budget_rounds=step,selected_round=best_step,best_dev_cost=best,elapsed_seconds=prior_seconds+time.perf_counter()-start)
        arrays={('w_'+k):x for k,x in payload['weights'].items()}
        arrays.update({('last_'+k):x for k,x in payload['last_weights'].items()})
        arrays.update(opt_m=payload['optimizer']['m'],opt_v=payload['optimizer']['v'],
                      last_m=m,last_v=v,
                      meta=np.asarray(json.dumps({k:x for k,x in payload.items() if k not in ('weights','last_weights','optimizer','last_optimizer')})))
        np.savez_compressed(dest/f'closed_{step}.npz',**arrays)
    if not resume_at:checkpoint(0)
    for step in range(resume_at+1,rounds+1):
        case_rng=np.random.default_rng(seed*100000+step)
        batch=[train[i] for i in case_rng.choice(len(train),2,replace=False)]
        rng=np.random.default_rng(seed*200000+step)
        noise=rng.normal(size=(directions,len(vector)))
        fraction=(step-resume_at)/(rounds-resume_at)
        sigma=.02*(1-fraction/2)
        costs=[]
        for direction in range(directions):
            pair=[]
            for sign in (1,-1):
                candidate=unflatten(vector+sign*sigma*noise[direction],names,shapes)
                score,rows=cost_cases(kind,candidate,batch);pair.append(score)
                all_rows.extend(dict(stage='candidate',round=step,direction=direction,sign=sign,**r) for r in rows)
            costs.append(pair)
        costs=np.asarray(costs)
        gradient=np.mean((costs[:,0]-costs[:,1])[:,None]*noise,0)/(2*sigma)
        gradient*=min(1.,2/(np.linalg.norm(gradient)+1e-8))
        m=.9*m+.1*gradient;v=.999*v+.001*gradient**2
        lr=.008*(1-.75*fraction)
        vector-=lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        if step%16==0 or step==rounds:
            score,rows=cost_cases(kind,unflatten(vector,names,shapes),dev)
            all_rows.extend(dict(stage='development',round=step,**r) for r in rows)
            if score<best:
                best=score;best_vector=vector.copy();best_step=step
                best_optimizer=dict(m=m.copy(),v=v.copy(),step=step)
            checkpoint(step)
            history.append(dict(round=step,dev_cost=score,best_dev=best,elapsed=prior_seconds+time.perf_counter()-start))
            pd.DataFrame(history).to_csv(dest/'closed_history.csv',index=False)
            pd.DataFrame(all_rows).to_csv(dest/'physical_training.csv',index=False)
            print(f'E0 physics {out.name}/{method}/{seed} {step}/{rounds}: dev={score:.3f}, best={best:.3f}',flush=True)
    save(dest/'complete.json',dict(method=method,seed=seed,rounds=rounds,supervised_updates=supervised_updates,
        actual_supervised_updates=actual_updates,
        parameter_count=len(vector),candidate_episodes=sum(r['stage']=='candidate' for r in all_rows),
        development_episodes=sum(r['stage']=='development' for r in all_rows),
        physical_steps=sum(r['physical_steps'] for r in all_rows),
        physical_simulated_seconds=sum(r['simulated_seconds']+1 for r in all_rows),
        episode_wall_seconds=sum(r['wall_seconds'] for r in all_rows),elapsed_wall_seconds=prior_seconds+time.perf_counter()-start,
        selected_round=best_step,best_dev_cost=best))
    return dict(method=method,seed=seed,best_dev=best)

def confirm_fit(args):
    out,method,seed,budgets,weight_sets=args;out=Path(out)
    worlds_=json.loads((out/'confirmation/worlds.json').read_text(encoding='utf-8'));rows=[]
    dest=out/'models'/method/str(seed);kind=KINDS[method];phase_rows=[]
    for budget in budgets:
        weights=weight_sets[budget]
        for case in worlds_:
            if budget!=budgets[-1] and case['condition']!='nominal':continue
            metric,trace=rollout(NumpyPolicy(kind,weights),case,plant=cached_plant(),collect=budget==budgets[-1])
            rows.append(dict(method=method,seed=seed,budget=budget,case_id=case['id'],base_id=case['base_id'],
                             family=case['family'],condition=case['condition'],mirror=case['mirror'],phase_pair=case['phase_pair'],**metric))
            if budget==budgets[-1]:
                phase=(trace['time'][:,None]*3+np.array([0.,.5,.5,0.])+case['phase0'])%1
                for leg in range(4):
                    for phase_bin in range(12):
                        mask=(phase[:,leg]>=phase_bin/12)&(phase[:,leg]<(phase_bin+1)/12)&(trace['time']>=.8)&trace['valid'].astype(bool)
                        if not mask.any():continue
                        phase_rows.append(dict(method=method,seed=seed,case_id=case['id'],base_id=case['base_id'],
                            condition=case['condition'],leg=leg,phase_bin=phase_bin,samples=int(mask.sum()),
                            S=float(trace['raw_activity'][mask,leg,0].mean()),P=float(trace['raw_activity'][mask,leg,1].mean()),
                            teacher_P=float(trace['teacher'][mask,leg,1].mean()),
                            loaded=float((trace['normal_force'][mask,leg]>5).mean()),
                            vx=float(trace['body'][mask,6].mean()),yaw_rate=float(trace['body'][mask,11].mean())))
                np.savez_compressed(out/'confirmation/trajectories'/f'{method}_{seed}_{case["id"]}.npz',
                    **{k:v for k,v in trace.items() if k!='resolved_events'},resolved_events=np.asarray(json.dumps(trace['resolved_events'])))
    pd.DataFrame(rows).to_csv(out/'confirmation'/f'{method}_{seed}.csv',index=False)
    pd.DataFrame(phase_rows).to_csv(out/'confirmation'/f'phase_{method}_{seed}.csv',index=False)
    print(f'E0 independent confirmation {method}/{seed}: {len(rows)} episodes',flush=True)
    return rows


def background_case(args):
    label,seed,case,weights,gain=args
    actor=TrainingReference(gain) if weights is None else NumpyPolicy('functional_memory',weights)
    metric,_=rollout(actor,case,plant=cached_plant(),collect=False)
    return dict(method=label,seed=seed,case_id=case['id'],base_id=case['base_id'],
                condition=case['condition'],family=case['family'],background_only=True,**metric)


class HealthyReplayPolicy:
    """Diagnostic removal of healthy-leg feedback, not a deployable baseline."""
    def __init__(self,kind,weights,activity,change):
        self.inner=NumpyPolicy(kind,weights);self.activity=activity;self.change=change
        self.healthy=[j for j in range(4) if j!=change['leg']]

    def reset(self):self.inner.reset();self.index=0

    def __call__(self,obs):
        raw=self.inner(obs);t=self.index*.02
        if self.change['time']<=t<self.change['end']:
            raw[self.healthy]=self.activity[self.index,self.healthy]
            self.inner.state=raw.copy()
        self.index+=1
        return raw


def feedback_probe_case(args):
    out,method,seed,case,weights=args;out=Path(out)
    nominal=case['id'].rsplit('_',1)[0]+'_nominal'
    with np.load(out/'confirmation/trajectories'/f'{method}_{seed}_{nominal}.npz') as z:
        activity=z['raw_activity'].copy();nominal_valid=bool(z['valid'].all())
    change=next(c for c in case['changes'] if 'leg' in c)
    actor=HealthyReplayPolicy(KINDS[method],weights,activity,change)
    metric,trace=rollout(actor,case,plant=cached_plant(),collect=False)
    if metric['fall'] or case['id']=='e0_743301_004_m0_p0_combined':
        measured={k:v for k,v in trace.items() if k not in ('teacher','teacher_history','normal_force','resolved_events')}
        np.savez_compressed(out/'confirmation/trajectories'/f'probe_healthy_{method}_{seed}_{case["id"]}.npz',
            **measured,resolved_events=np.asarray(json.dumps(trace['resolved_events'])))
    return dict(method=method,seed=seed,case_id=case['id'],base_id=case['base_id'],
        family=case['family'],condition=case['condition'],nominal_replay_complete=nominal_valid,
        intervention='healthy legs replay nominal activities during traction loss',**metric)
