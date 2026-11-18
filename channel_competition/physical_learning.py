"""Fresh MuJoCo rollouts for recurrent joint-intention/motor PPO.

Only observation/state/action records produced by the current frozen collection
checkpoint enter each PPO update. Truth supplies task rewards, never policy
inputs. Historical demonstrations and classical controller actions are unused.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from common.experiment import save_json
from common.go2.geometry import footprint_boundary_clearance
from channel_competition.bio_experiment import snapshot
from channel_competition.bio_navigation import model_from_checkpoint,neural_motor_command
from channel_competition.fly_navigation import FlyIntentNetwork
from channel_competition.bio_simulation import protocol
from channel_competition.dynamic_mppi_experiment import run_job
from channel_competition.spatial_training import ppo_update,advantages


ROOT=Path('channel_competition/results/coordinated_learning_01')


@torch.no_grad()
def pack_rollouts(model,rows,credit_mode='legacy'):
    """Reconstruct pre-choice values and densities at the collection weights."""
    episodes=[];maximum_error=0.;maximum_batch_error=0.;single_checks=0
    for row in rows:
        trace=json.loads(Path(row['controller']['trace']).read_text(encoding='utf-8'))
        count=len(trace)
        def tensor(key):return torch.tensor([r[key] for r in trace],dtype=torch.float32)
        ego,objects=tensor('observation'),tensor('objects')
        initial=model.initial(1)
        state_names=getattr(model,'recurrent_state_names',('fast','adaptation','sustained','intent'))
        states=tuple(torch.cat((start,tensor(key)[:-1]),0) for start,key in zip(initial,state_names))
        choices=dict(intent=tensor('intent'),refresh=tensor('intent_refresh')) if isinstance(model,FlyIntentNetwork) else {}
        mean,value,_,neural=model.policy(ego,objects,states,**choices)
        latent=tensor('motor_logits')
        replay=neural_motor_command(model,mean+tensor('motor_residual'),neural)
        errors=(replay-tensor('command')).abs().amax(-1)
        maximum_batch_error=max(maximum_batch_error,float(errors.max()))
        # Direction-vector normalization can amplify float32 GEMM differences
        # between online batch=1 and an entire episode. Verify affected samples
        # with the actual online batch shape before treating this as a mismatch.
        for index in torch.nonzero(errors>1e-5).flatten().tolist():
            m,_,_,n=model.policy(ego[index:index+1],objects[index:index+1],
                tuple(s[index:index+1] for s in states),**{k:v[index:index+1] for k,v in choices.items()})
            action=neural_motor_command(model,m+tensor('motor_residual')[index:index+1],n)
            errors[index]=(action-tensor('command')[index]).abs().max();single_checks+=1
        maximum_error=max(maximum_error,float(errors.max()))
        reconstructed=(model.motor_log_prob(mean,neural,latent)+neural['intent_log_prob'] if choices else
            torch.distributions.Normal(mean,model.log_std.exp()).log_prob(latent).sum(-1))
        if 'behavior_log_prob' in trace[0]:
            log_prob=tensor('behavior_log_prob')
        elif choices:
            # Older physical traces already retain every quantity needed for
            # their exact behavior density; do not replace it by batched means.
            saved_mean=torch.stack((tensor('travel_intent'),tensor('turn_intent')),-1)
            saved_neural={k:tensor(k) for k in ('goal_amplitude','motor_base_inhibition','velocity_feedback')}
            log_prob=model.motor_log_prob(saved_mean,saved_neural,latent)+tensor('intent_log_prob')
        else:log_prob=reconstructed
        with np.load(row['source']) as a:
            times=a['time']+.02;poses=a['pose'];commands=a['command']
        ends=np.array([r['time_s'] for r in trace[1:]]+[row['elapsed_s']])
        indices=np.searchsorted(times,ends+1e-8,side='right')-1
        positions=poses[indices,:2]
        start=np.asarray(row['spec']['start'])[:2]
        goal=np.asarray(row['spec']['goal'])[:2]
        distance=np.linalg.norm(np.vstack((start,positions))-goal,axis=1)
        intervals=ends-np.array([r['time_s'] for r in trace])
        command=tensor('command').numpy();previous=np.vstack((np.zeros(2),command[:-1]))
        progress_scale=max(float(distance[0]),1.) if credit_mode=='episode' else 1.
        reward=2.*(distance[:-1]-distance[1:])/progress_scale-.01*intervals/model.p.step_s
        reward-=.005*np.square(command-previous).sum(1)
        # Physical contact replaces proxy-envelope penetration. A positive
        # conservative margin is never a physical failure penalty.
        reward[-1]+=12.*row['safe_completed']-8.*row['collision']-8.*row['tilt_violation']
        gaps=footprint_boundary_clearance(poses,row['spec']['limits'])
        outside=np.flatnonzero(gaps<0.)
        if len(outside):
            decision=min(int(np.searchsorted(ends,times[outside[0]])),count-1)
            reward[decision]-=8.
        done=torch.zeros(count,dtype=torch.bool);done[-1]=True
        episodes.append(dict(ego=ego,objects=objects,states=states,**choices,
            latent=latent,log_prob=log_prob,value=value,reward=torch.tensor(reward,dtype=torch.float32),
            done=done,valid=torch.ones(count,dtype=torch.bool)))
    if maximum_error>1e-5:
        raise ValueError(f'Physical action replay mismatch: {maximum_error}')
    length=32*((max(len(e['valid']) for e in episodes)+31)//32)
    data={}
    for key in episodes[0]:
        if key=='states':continue
        sample=episodes[0][key]
        value=torch.zeros((length,len(rows),*sample.shape[1:]),dtype=sample.dtype)
        if key=='done':value.fill_(True)
        for i,e in enumerate(episodes):value[:len(e[key]),i]=e[key]
        data[key]=value
    data['states']=tuple(torch.zeros((length,len(rows),*s.shape[1:])) for s in episodes[0]['states'])
    for i,e in enumerate(episodes):
        for destination,source in zip(data['states'],e['states']):destination[:len(source),i]=source
    if credit_mode=='episode':
        data['loss_weight']=data['valid'].float()/data['valid'].sum(0)[None]
    return data,dict(maximum_command_replay_error=maximum_error,maximum_batched_command_difference=maximum_batch_error,
        single_sample_replay_checks=single_checks,active_transitions=int(data['valid'].sum()),
        collection_successes=sum(r['safe_completed'] for r in rows),collection_contacts=sum(r['collision'] for r in rows))


def fit_critic(model,optimizer,data,steps,generator,refresh_baseline=False):
    """Fit values to fresh returns, optionally resetting the baseline for same-batch PPO."""
    valid=data['valid']
    with torch.no_grad():
        _,returns=advantages(data['reward'],data['value'],data['done'],valid)
        features,_=model.features(data['ego'][valid],data['objects'][valid])
        context=model.value_context(features,tuple(s[valid] for s in data['states']))
        target=returns[valid]
        weight=data.get('loss_weight',valid.float())[valid]
        weight=weight/weight.sum()
        def quality(prediction):
            error=prediction-target
            variance=((target-(target*weight).sum()).square()*weight).sum()
            residual=((error-(error*weight).sum()).square()*weight).sum()
            return dict(mse=float((error.square()*weight).sum()),
                explained_variance=float(1.-residual/variance.clamp_min(1e-8)))
        before=quality(model.critic(context).mean(1).squeeze(-1))
    for _ in range(steps):
        ids=torch.multinomial(weight,min(1024,len(target)),replacement=True,generator=generator)
        optimizer.zero_grad(set_to_none=True)
        prediction=model.critic(context[ids]).mean(1).squeeze(-1)
        loss=(prediction-target[ids]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.critic.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        fitted=model.critic(context).mean(1).squeeze(-1)
        result=dict(value_fit_steps=steps,value_fit_before=before,value_fit_after=quality(fitted))
        if refresh_baseline:
            result['mean_absolute_baseline_change']=float(((fitted-data['value'][valid]).abs()*weight).sum())
            data['value'][valid]=fitted
    return result


def training_optimizer(model,rate_scale=1.,scope='all',intent_rate_multiplier=1.):
    """Limit updates to the selected navigation pathways and the critic."""
    if scope=='passage':
        actor=[*model.proposal_feedback.parameters(),*model.premotor_feedback.parameters()]
        active={id(p) for p in (*actor,*model.critic.parameters())}
        for p in model.parameters():p.requires_grad_(id(p) in active)
        return torch.optim.Adam([dict(params=actor,lr=.0005*rate_scale),
                                 dict(params=model.critic.parameters(),lr=.0015*rate_scale)])
    for name,parameter in model.named_parameters():
        parameter.requires_grad_(scope=='all' or name.startswith(('intent_target.','intent_timescale.','critic.')))
    groups=[dict(params=[p for n,p in model.named_parameters()
                        if p.requires_grad and not n.startswith(('critic.','anticipation.'))],
                 lr=.0005*rate_scale*(intent_rate_multiplier if scope=='intent' else 1.)),
            dict(params=model.critic.parameters(),lr=.0015*rate_scale)]
    anticipation=[p for p in model.anticipation.parameters() if p.requires_grad]
    if anticipation:groups.append(dict(params=anticipation,lr=.003*rate_scale))
    return torch.optim.Adam(groups)


def train(folder,initial,updates=12,batch=8,workers=4,seed=98817,balanced=False,cases_root=ROOT,
          training_cases=None,heading_cue='landmarks',align_start=False,deadline=60.,rate_scale=1.,resume_collection=False,
          credit_mode='legacy',critic_steps=0,critic_warmup=0,max_backtracks=3,training_scope='all',ppo_epochs=3,
          intent_rate_multiplier=1.,critic_prefit_first=False,associate_detections=False):
    if critic_prefit_first and (critic_steps<=0 or critic_warmup):
        raise ValueError('First-collection prefit needs positive critic steps and zero critic-only collections.')
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'completion.json').exists():raise FileExistsError('Retain the completed run under its existing name.')
    torch.set_num_threads(2);torch.manual_seed(seed)
    shutil.copy2(initial,folder/'initial.pt');snapshot(folder/'resumed_source' if resume_collection else folder)
    model=model_from_checkpoint(torch.load(initial,map_location='cpu',weights_only=False))
    if resume_collection:
        assert not (folder/'learning.json').exists(),'Resume only before the first optimizer update'
        collected=torch.load(folder/'collection_01.pt',map_location='cpu',weights_only=False)
        assert all(torch.equal(v,collected['model'][k]) for k,v in model.state_dict().items()),'Collection must use the identical policy'
    optimizer=training_optimizer(model,rate_scale,training_scope,intent_rate_multiplier)
    if training_cases:
        cases=json.loads(Path(training_cases).read_text(encoding='utf-8'));full,transfer=cases[:2],cases[2:]
    else:
        full=json.loads((cases_root/'full_cases.json').read_text(encoding='utf-8'))[:4]
        transfer=json.loads((cases_root/'transfer_cases.json').read_text(encoding='utf-8'))
    rng=np.random.default_rng(seed);history=[];began=time.perf_counter()
    save_json(folder/'training_cases.json',full+transfer)
    save_json(folder/'protocol.json',dict(initial=str(initial),cases_root=str(cases_root),updates=updates,batch=batch,seed=seed,
        heading_cue=heading_cue,align_start_after_warmup=align_start,deadline_s=deadline,learning_rate_scale=rate_scale,
        anonymous_detection_association=associate_detections,
        source='Fresh MuJoCo legged-Go2 experience with causal physical sensing; renewal intention plus upstream motor exploration for functional networks, ordinary motor exploration for GRU.',
        curriculum=('Shuffle all supplied development cases before repeating; each update uses fresh environment/policy seeds.' if balanced else
            'Two draws from the first task group, then draws from remaining development cases; fresh environment/policy seeds.'),
        reward=('2*distance progress/max(initial goal distance,1m)' if credit_mode=='episode' else '2*distance progress')+
            ' -0.01 per 0.1s -0.005 command-change squared; +12 safe traversal, -8 actual contact, -8 tilt, -8 first map crossing. No conservative object-envelope penalty; no arrival reward.',
        boundary='Actual contacts terminate the training environment. No action is overridden. Historical episodes are not reused in PPO.',
        optimizer='Recurrent PPO, 32-step gradient windows; base actor LR .0005, anticipation .003, critic .0015, all multiplied by learning_rate_scale. Log probabilities use the current collection checkpoint.',
        training_scope=training_scope,ppo_epochs=ppo_epochs,intent_rate_multiplier=intent_rate_multiplier,
        trainable_parameters=[n for n,p in model.named_parameters() if p.requires_grad],
        credit_mode=credit_mode,
        progress_divisor='max(initial goal distance in metres, 1)' if credit_mode=='episode' else 1.,
        loss_weight='Each episode has total weight one, including advantage moments and KL.' if credit_mode=='episode' else 'Each valid timestep has equal weight.',
        critic_fit_steps_per_collection=critic_steps,critic_only_initial_collections=critic_warmup,
        critic_prefit_first=critic_prefit_first,
        max_kl_backtracks=max_backtracks,
        selection='Save every four updates for bounded development checks; do not overwrite the starting candidate.',
        resumed_first_collection=resume_collection))
    for update in range(updates):
        checkpoint=folder/f'collection_{update+1:02}.pt'
        torch.save(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict(),
            training=dict(physical_ppo_completed_updates=update)),checkpoint)
        jobs=[]
        order=np.resize(rng.permutation(len(full)+len(transfer)),batch) if balanced else None
        for i in range(batch):
            pool=full if i<2 else transfer
            case=deepcopy((full+transfer)[order[i]] if balanced else pool[int(rng.integers(len(pool)))])
            case['seed']=10*seed+100*update+i
            target=folder/f'update_{update+1:02}'/f'episode_{i+1:02}';target.mkdir(parents=True,exist_ok=resume_collection and update==0)
            plan=protocol(heading_cue);plan.update(deadline_s=deadline,bio_checkpoint=str(checkpoint.resolve()),
                sampling_mode='joint' if isinstance(model,FlyIntentNetwork) else 'motor_only',stop_on_contact=True,
                align_start_after_warmup=align_start,associate_detections=associate_detections)
            jobs.append((target,case,plan,f'physical_ppo_{update+1:02}'))
        if resume_collection and update==0:
            rows=json.loads((folder/'update_01'/'episodes.json').read_text(encoding='utf-8'))
            assert len(rows)==batch
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(run_job,jobs))
        save_json(folder/f'update_{update+1:02}'/'episodes.json',rows)
        data,metrics=pack_rollouts(model,rows,credit_mode)
        generator=torch.Generator().manual_seed(10*seed+update)
        prefit=critic_prefit_first and update==0
        learning={}
        if prefit:
            learning=fit_critic(model,optimizer,data,critic_steps,generator,refresh_baseline=True)
        if update>=critic_warmup:
            learning.update(ppo_update(model,optimizer,data,generator,max_backtracks=max_backtracks,epochs=ppo_epochs))
        else:
            learning.update(optimizer_steps=0,critic_only=True)
        if critic_steps and not prefit:
            learning.update(fit_critic(model,optimizer,data,critic_steps,generator))
        history.append(dict(update=update+1,**metrics,**learning,
            simulated_seconds=sum(r['simulated_seconds'] for r in rows),worker_wall_seconds=sum(r['wall_seconds'] for r in rows)))
        costs=dict(collection_updates=update+1,new_optimizer_steps=sum(h.get('optimizer_attempts',h['optimizer_steps'])+h.get('value_fit_steps',0) for h in history),
            actor_optimizer_steps=sum(h['optimizer_steps'] for h in history),
            rejected_optimizer_attempts=sum(h.get('rejected_optimizer_attempts',0) for h in history),
            additional_value_optimizer_steps=sum(h.get('value_fit_steps',0) for h in history),
            active_physical_transitions=sum(h['active_transitions'] for h in history),physical_episodes=(update+1)*batch,
            simulated_seconds=sum(h['simulated_seconds'] for h in history),
            worker_wall_seconds=sum(h['worker_wall_seconds'] for h in history),wall_seconds=time.perf_counter()-began,
            source=str(initial),currency_cost=None)
        save_json(folder/'learning.json',history);save_json(folder/'completion.json',costs)
        payload=dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict(),training=costs)
        torch.save(payload,folder/'controller.pt')
        if (update+1)%4==0 or update+1==updates:torch.save(payload,folder/f'update_{update+1:02}.pt')
        print('PHYSICAL PPO',update+1,'safe',metrics['collection_successes'],'/',batch,
            'contact',metrics['collection_contacts'],'replay',metrics['maximum_command_replay_error'],
            'optim',learning['optimizer_steps'],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'physical_ppo')
    p.add_argument('--initial',type=Path,default=ROOT/'physical_refine/selected.pt')
    p.add_argument('--updates',type=int,default=12)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=98817)
    p.add_argument('--balanced',action='store_true')
    p.add_argument('--cases-root',type=Path,default=ROOT)
    p.add_argument('--training-cases',type=Path)
    p.add_argument('--heading-cue',choices=['landmarks','object_axis'],default='landmarks')
    p.add_argument('--align-start',action='store_true');p.add_argument('--deadline',type=float,default=60.)
    p.add_argument('--rate-scale',type=float,default=1.)
    p.add_argument('--resume-collection',action='store_true',help='Reuse an identical first collection interrupted before any PPO update.')
    p.add_argument('--credit-mode',choices=['legacy','episode'],default='legacy')
    p.add_argument('--critic-steps',type=int,default=0)
    p.add_argument('--critic-warmup',type=int,default=0)
    p.add_argument('--critic-prefit-first',action='store_true',
        help='Fit the critic before the first PPO update and use its refreshed baseline on that same collection.')
    p.add_argument('--max-backtracks',type=int,default=3,help='Check post-update KL and retry at halved rates; zero explicitly replays the old pre-update check.')
    p.add_argument('--training-scope',choices=['all','intent','passage'],default='all')
    p.add_argument('--ppo-epochs',type=int,default=3)
    p.add_argument('--intent-rate-multiplier',type=float,default=1.)
    p.add_argument('--associate-detections',action='store_true',help='Train on timestamp-associated anonymous boxes.')
    a=p.parse_args();train(a.output,a.initial,a.updates,a.batch,a.workers,a.seed,a.balanced,a.cases_root,
        a.training_cases,a.heading_cue,a.align_start,a.deadline,a.rate_scale,a.resume_collection,
        a.credit_mode,a.critic_steps,a.critic_warmup,a.max_backtracks,a.training_scope,a.ppo_epochs,a.intent_rate_multiplier,
        a.critic_prefit_first,a.associate_detections)


if __name__=='__main__':main()
