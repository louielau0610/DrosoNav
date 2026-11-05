"""Small causal same-domain reference-gain fit; not a new allocation controller."""
import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .e0_world import TrainingReference,rollout
from .e0_workers import cached_plant,save

LOW=np.array([.5,.0,.8,.0,.0]);HIGH=np.array([4.,1.,3.,.1,.8])
INITIAL=np.array([1.8,.3,1.2,.046,.3])


def gains(vector):return LOW+(HIGH-LOW)/(1+np.exp(-vector))


def evaluate(args):
    gain,case=args
    metric,_=rollout(TrainingReference(gain),case,plant=cached_plant(),collect=False)
    return dict(case_id=case['id'],gains=list(gain),**metric)


def tune(out,workers=4):
    dest=out/'reference_tuning';dest.mkdir(exist_ok=False)
    train=json.loads((out/'development/train_worlds.json').read_text())
    dev=json.loads((out/'development/dev_worlds.json').read_text())
    vector=np.log((INITIAL-LOW)/(HIGH-INITIAL));m=np.zeros(5);v=np.zeros(5)
    rows=[];history=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        baseline=list(pool.map(evaluate,[(INITIAL,c) for c in dev]));rows.extend(dict(stage='baseline',round=0,**r) for r in baseline)
        original=float(np.mean([r['task_cost'] for r in baseline]));best=original;selected=INITIAL.copy()
        for step in range(1,33):
            rng=np.random.default_rng(740101+step);indices=rng.choice(len(train),2,replace=False)
            noise=rng.normal(size=(4,5));tasks=[]
            for d in range(4):
                for sign in (1,-1):
                    for j in indices:tasks.append((gains(vector+sign*.25*noise[d]),train[j]))
            candidate=list(pool.map(evaluate,tasks));rows.extend(dict(stage='candidate',round=step,**r) for r in candidate)
            costs=np.asarray([r['task_cost'] for r in candidate]).reshape(4,2,2).mean(-1)
            gradient=np.mean((costs[:,0]-costs[:,1])[:,None]*noise,0)/.5
            m=.9*m+.1*gradient;v=.999*v+.001*gradient**2
            vector-=.10*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            if step%8==0:
                checked=list(pool.map(evaluate,[(gains(vector),c) for c in dev]));rows.extend(dict(stage='development',round=step,**r) for r in checked)
                score=float(np.mean([r['task_cost'] for r in checked]))
                if score<best:best=score;selected=gains(vector).copy()
                history.append(dict(round=step,dev_cost=score,best=best,gains=list(gains(vector))))
                save(dest/'history.json',history)
                print(f'E0 reference-gain development {step}/32: {score:.4f}, best={best:.4f}',flush=True)
    save(dest/'physical_episodes.json',rows)
    save(dest/'result.json',dict(original_dev_cost=original,best_dev_cost=best,selected_gains=selected.tolist(),
        relative_improvement=(original-best)/original,episodes=len(rows),physical_steps=sum(r['physical_steps'] for r in rows),
        teacher_policy_calls=sum(r['teacher_queries'] for r in rows),same_observation_and_action_domain=True,
        no_future_information=True,selection='Development only; explicit reference, not a learned neural architecture.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
    tune(a.output,a.workers)
