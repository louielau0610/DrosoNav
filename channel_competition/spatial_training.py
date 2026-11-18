"""Shared exploratory trainer: motor bootstrap, then recurrent PPO returns.

The calibrated planar plant and causal sensing assumptions are reused. Training
rewards use environment truth; policy and critic both see only causal inputs.
No reference path, action teacher, collision mask or online safety layer exists.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from common.go2.response import load_response
import shutil
import time
import torch
from torch import nn
from torch.nn import functional as F
from common.experiment import save_json
from common.go2.geometry import FOOTPRINT
from common.go2.completion import ARRIVAL_MODE, GOAL_MARKER_RADIUS_M, goal_reached, obstacle_region_cleared,obstacle_tail_clearances
from channel_competition.bio_navigation import encode_observation, model_from_checkpoint, neural_motor_command
from channel_competition.bio_training import sample_world, moving_objects, surface_visibility, clearance, proxy_failure, rollout, SUBTASKS, body_response_features
from channel_competition.spatial_navigation import SpatialTurnNetwork
from channel_competition.gru_navigation import DirectionalGRUNetwork,BodyAwareGRUNetwork
from channel_competition.fly_navigation import FlyNavigationNetwork,FlyIntentNetwork,FlyIntentCompetitionNetwork,FlyLocalGoalNetwork,FlyPredictiveNavigationNetwork,FlyIntendedMotionNetwork,FlyMotionDirectionNetwork,FlyBodyFieldNetwork,FlyNormalizedMotionNetwork,FlyBoundaryFieldNetwork,FlyFrontalMotionNetwork,FlyTurningBodyNetwork,FlyAdaptiveBodyNetwork,FlyGoalMemoryNetwork,FlyTopographicMotionNetwork


LEARNING_SUBTASKS=('near_goal','near_obstacle','ordinary','single_obstacle',
                   'single_barrier','turning_start','turning_middle','crossing')
SINGLE_SUBTASKS=('arrival_far','arrival_near','single_positive','single_negative','rejoin_positive','rejoin_negative')
STATIC_SUBTASKS=('arrival','single','pair','four','five','sequence_middle')


def random_streams(seed,device='cpu'):
    """Independent environment, intention and motor streams; never share state."""
    return {name:torch.Generator(device=device).manual_seed(seed+offset)
            for name,offset in (('environment',0),('intention',100003),('motor',200003))}


class NavigationProxy:
    """Clear the obstacle region without penetration; margins remain soft."""
    def __init__(self,world,generator,dt=.1,noise=True):
        self.world,self.generator,self.dt,self.noise=world,generator,dt,noise
        self.pose=world['pose'].clone();self.batch=len(self.pose);self.device=self.pose.device
        self.velocity=self.pose.new_zeros(self.batch,2);self.lateral=self.pose.new_zeros(self.batch)
        self.previous=self.velocity.clone();self.previous_xy=self.pose[:,:2].clone()
        self.previous_sensed=self.previous_xy.clone();self.measured_world=self.velocity.clone()
        if 'initial_velocity' in world:
            self.velocity=world['initial_velocity'].clone();self.lateral=world['initial_lateral'].clone()
            self.previous=world['previous_command'].clone()
            c,s=self.pose[:,2].cos(),self.pose[:,2].sin()
            self.measured_world=torch.stack((self.velocity[:,0]*c-self.lateral*s,
                                            self.velocity[:,0]*s+self.lateral*c),-1)
            self.previous_xy=self.pose[:,:2]-self.measured_world*dt
            self.previous_sensed=self.pose[:,:2]-self.measured_world*(1.4*dt)
        self.memory=torch.zeros_like(world['actors']);self.ages=world['track_age'].clone()
        self.finished=torch.zeros(self.batch,dtype=torch.bool,device=self.device)
        self.failed=self.finished.clone();self.reported=self.finished.clone();self.true_arrival=self.finished.clone()
        self.success_mode=world.get('success_mode','obstacle_clearance')
        self.avoidance_success=self.finished.clone();self.success=self.finished.clone()
        self.initial_actor_centers=moving_objects(world,0.)[:,:,:2].clone()
        self.minimum=self.pose.new_full((self.batch,),10.)
        self.object_minimum=self.minimum.clone();self.boundary_minimum=self.minimum.clone()
        self.passed=self.finished[:,None].expand(-1,world['actors'].shape[1]).clone()
        self.initially_past=self.barriers_passed()
        self.distance=(self.pose[:,:2]-world['goal'][:,:2]).norm(dim=-1)
        self.heading_std=.03+.22*torch.rand(self.batch,device=self.device,generator=generator)
        self.steps=0

    def normal(self,like):
        return torch.randn(like.shape,device=self.device,generator=self.generator)

    def barriers_passed(self):
        actors=self.world['actors']
        count=self.world.get('barrier_count',2*(self.world['subtask']>=2))
        valid=(torch.arange(actors.shape[1],device=self.device)[None]<count[:,None])&(actors[:,:,7]>0)
        # A midway reset can be off the lane center. Count passed barriers along
        # the same course axis as a full run of the fixed curriculum.
        course_start=self.world.get('barrier_course_start',self.world['pose'])
        gaps=obstacle_tail_clearances(self.pose,course_start,self.world['goal'],
            actors[:,:,:2],actors[:,:,8:10],actors[:,:,10])
        return (gaps>0.)&valid

    def observation(self,parameters):
        w=self.world;t=self.steps*self.dt;age=w['track_age']
        old=moving_objects(w,t-age)
        visible=surface_visibility(self.pose,old)
        self.memory=torch.where(visible[...,None],old,self.memory)
        self.ages=torch.where(visible,age,self.ages+self.dt)
        self.memory=self.memory*(self.ages<=1.2)[...,None]
        observations=self.memory.clone();observations[:,:,5]=self.ages;observations[:,:,6]=.035
        object_noise=self.normal(observations[:,:,:4]) if self.noise else torch.zeros_like(observations[:,:,:4])
        pose_noise=self.normal(self.pose) if self.noise else torch.zeros_like(self.pose)
        velocity_noise=self.normal(self.velocity) if self.noise else torch.zeros_like(self.velocity)
        self.sensor_innovations=torch.cat((object_noise.flatten(1),pose_noise,velocity_noise),-1)
        observations[:,:,:4]+=object_noise*self.pose.new_tensor([.025,.025,.07,.07])
        sensed=self.pose.clone();sensed[:,:2]=.4*self.previous_xy+.6*self.pose[:,:2]
        sensed+=pose_noise*self.pose.new_tensor([.002,.002,.012])
        self.measured_world+=(1.-torch.exp(self.pose.new_tensor(-self.dt/.12)))*((sensed[:,:2]-self.previous_sensed)/self.dt-self.measured_world)
        measured=torch.stack((self.measured_world[:,0]*sensed[:,2].cos()+self.measured_world[:,1]*sensed[:,2].sin(),self.velocity[:,1]),-1)
        measured+=velocity_noise*.02
        self.observed_arrival=goal_reached(sensed,w['goal'])
        self.previous_xy=self.pose[:,:2].clone();self.previous_sensed=sensed[:,:2].clone()
        return encode_observation(sensed,measured,w['goal'],w['limits'],observations,self.previous,
                                  self.heading_std,parameters.multiscale_goal,True,parameters.circuit_version)

    def step(self,command):
        active=~self.finished;w=self.world;dt=self.dt
        if 'body_response' in w:
            features=body_response_features(self.velocity,self.lateral,command,w['body_response'].shape[-1])
            response=(w['body_response']*features[:,None]).sum(-1)
            velocity,lateral=response[:,:2],response[:,2]
        else:
            velocity=self.velocity+(1.-torch.exp(-dt/w['lag']))*(command*w['gain']+w['bias']-self.velocity)
            lateral=self.lateral
        heading=self.pose[:,2]+velocity[:,1]*dt
        xy=self.pose[:,:2]+dt*torch.stack((velocity[:,0]*heading.cos()-lateral*heading.sin(),
                                         velocity[:,0]*heading.sin()+lateral*heading.cos()),-1)
        self.pose=torch.where(active[:,None],torch.cat((xy,heading[:,None]),-1),self.pose)
        self.velocity=torch.where(active[:,None],velocity,self.velocity)
        self.lateral=torch.where(active,lateral,self.lateral)
        distance=(self.pose[:,:2]-w['goal'][:,:2]).norm(dim=-1)
        self.steps+=1
        actors=moving_objects(w,self.steps*dt)
        all_gaps=clearance(self.pose,actors,w['limits'])
        count=w['actors'].shape[1]
        gaps=all_gaps.amin(-1)
        self.minimum=torch.where(active,torch.minimum(self.minimum,gaps),self.minimum)
        self.object_minimum=torch.where(active,torch.minimum(self.object_minimum,all_gaps[:,:count].amin(-1)),self.object_minimum)
        self.boundary_minimum=torch.where(active,torch.minimum(self.boundary_minimum,all_gaps[:,count:].amin(-1)),self.boundary_minimum)
        unsafe=active&proxy_failure(all_gaps)
        true=active&(~unsafe)&goal_reached(self.pose,w['goal'])
        report=active&(~unsafe)&self.observed_arrival
        self.failed|=unsafe;self.true_arrival|=true;self.reported|=report
        cleared=active&(~unsafe)&obstacle_region_cleared(self.pose,w['pose'],w['goal'],
            actors[:,:,:2],actors[:,:,8:10],actors[:,:,10],self.initial_actor_centers,actors[:,:,7]>0)
        self.avoidance_success|=cleared
        success=true if self.success_mode=='goal_marker_overlap' else cleared
        self.success|=success
        potential=2.*(self.distance-distance)
        if self.success_mode=='goal_marker_overlap':
            potential=potential+1.5*(.1/(.1+distance)-.1/(.1+self.distance))
        reward=potential-.01-.1*F.relu(.2-gaps)-.005*(command-self.previous).square().sum(-1)
        reward=reward+12.*success-8.*unsafe
        reward=reward*active
        self.passed|=self.barriers_passed()&active[:,None]&(~unsafe[:,None])
        self.finished|=unsafe|success
        self.distance=distance;self.previous=torch.where(active[:,None],command,self.previous)
        return reward,self.finished.clone(),active

    def metrics(self):
        arrived=self.true_arrival&(~self.failed)
        avoided=self.avoidance_success&(~self.failed);succeeded=self.success&(~self.failed)
        result=dict(success_mode=self.success_mode,proxy_success_fraction=float(succeeded.float().mean()),
            proxy_avoidance_fraction=float(avoided.float().mean()),proxy_arrival_fraction=float(arrived.float().mean()),
            arrival_mode=ARRIVAL_MODE,arrival_radius_m=GOAL_MARKER_RADIUS_M,
            collision_fraction=float((self.object_minimum<0).float().mean()),
            footprint_boundary_violation_fraction=float((self.boundary_minimum<0).float().mean()),
            clearance_margin_warning_fraction=float((self.minimum<.05).float().mean()),
            safety_metric_scope='Proxy envelope penetration or map crossing ends training; 5 cm buffer is a warning and soft cost, not MuJoCo contact.',
            safety_failure_fraction=float(self.failed.float().mean()),
            false_observed_arrival_fraction=float((self.reported&~self.true_arrival).float().mean()),
            mean_final_distance_m=float(self.distance.mean()),subtasks={})
        counts=self.world.get('barrier_count',2*(self.world['subtask']>=2))
        for i,name in enumerate(self.world.get('subtask_names',SUBTASKS)):
            selected=self.world['subtask']==i
            if selected.any():
                result['subtasks'][name]=dict(count=int(selected.sum()),
                    proxy_success_fraction=float(succeeded[selected].float().mean()),
                    proxy_avoidance_fraction=float(avoided[selected].float().mean()),
                    proxy_arrival_fraction=float(arrived[selected].float().mean()),
                    safety_failure_fraction=float(self.failed[selected].float().mean()),
                    clearance_margin_warning_fraction=float((self.minimum[selected]<.05).float().mean()),
                    mean_final_distance_m=float(self.distance[selected].mean()),
                    first_barrier_passed_fraction=float(self.passed[selected,0].float().mean()) if (counts[selected]>=1).all() else None,
                    second_barrier_passed_fraction=float(self.passed[selected,1].float().mean()) if (counts[selected]>=2).all() else None,
                    per_barrier_passed_fraction=[float(self.passed[selected,j].float().mean()) for j in range(int(counts[selected].min()))],
                    all_barriers_passed_fraction=float((self.passed[selected].sum(-1)>=counts[selected]).float().mean()) if (counts[selected]>0).all() else None,
                    newly_passed_barriers_mean=float((self.passed[selected]&~self.initially_past[selected]).float().sum(-1).mean()))
        return result


def advantages(rewards,values,done,valid,gamma=.999,lam=1.):
    """Episode returns cross recurrent gradient windows; terminal/padded steps do not.

    The collection horizon is the task deadline, so its terminal value is zero.
    Default lambda=1 includes all later sampled rewards, including collisions.
    """
    carry=torch.zeros_like(values[0]);next_value=torch.zeros_like(carry)
    output=torch.zeros_like(rewards)
    for t in reversed(range(len(rewards))):
        alive=(~done[t]).float()
        delta=rewards[t]+gamma*next_value*alive-values[t]
        carry=(delta+gamma*lam*alive*carry)*valid[t]
        output[t]=carry;next_value=values[t]
    return output,output+values


@torch.no_grad()
def collect(model,world,steps,generator,stochastic=True,noise=True,diagnostics=False,intent_exploration='gaussian',
            streams=None,intent_stochastic=None,motor_stochastic=None):
    """PPO samples both channels; individual overrides are diagnostic rollouts."""
    # One root draw per collection keeps training streams fresh. Explicit
    # streams let probes match innovations across different sampling choices.
    if streams is None:
        seed=int(torch.randint(0,2**31-1,(),device=world['pose'].device,generator=generator))
        streams=random_streams(seed,world['pose'].device)
    env=NavigationProxy(world,streams['environment'],model.p.step_s,noise)
    state=model.initial(env.batch,env.device)
    data={key:[] for key in ('ego','objects','latent','log_prob','value','reward','done','valid')}
    intention=isinstance(model,FlyIntentNetwork)
    if intention:data['intent']=[]
    deployment_renewal=getattr(model,'deployment_intent_renewal',False)
    intent_stochastic=(stochastic or deployment_renewal) if intent_stochastic is None else intent_stochastic
    motor_stochastic=stochastic if motor_stochastic is None else motor_stochastic
    renewal=intention and intent_stochastic and (intent_exploration=='renewal' or deployment_renewal)
    if renewal:data['refresh']=[]
    trace={}
    states=[[] for _ in state]
    for _ in range(steps):
        ego,objects=env.observation(model.p)
        for saved,current in zip(states,state):saved.append(current.clone())
        options=dict(sample_intent=intent_stochastic,generator=streams['intention'],renewal=renewal) if intention else {}
        mean,value,state,neural=model.policy(ego,objects,state,**options)
        distribution=torch.distributions.Normal(mean,model.log_std.exp())
        motor_noise=torch.randn(mean.shape,device=mean.device,generator=streams['motor'])
        latent=mean+model.log_std.exp()*motor_noise if motor_stochastic else mean
        command=neural_motor_command(model,latent,neural)
        pre_pose=env.pose.clone() if diagnostics else None
        reward,done,valid=env.step(command)
        if hasattr(model,'motor_log_prob'):
            latent=neural['motor_logits']
            log_prob=model.motor_log_prob(mean,neural,latent)
        else:log_prob=distribution.log_prob(latent).sum(-1)
        if intention:
            log_prob=log_prob+neural['intent_log_prob']
            data['intent'].append(neural['intent'])
            if renewal:data['refresh'].append(neural['intent_refresh'])
        row=(ego,objects,latent,log_prob,value,reward,done,valid)
        for key,item in zip(('ego','objects','latent','log_prob','value','reward','done','valid'),row):data[key].append(item)
        if diagnostics:
            values=dict(pose=env.pose.clone(),pre_pose=pre_pose,command=command,mean=mean,
                sensor_innovations=env.sensor_innovations,motor_innovations=motor_noise,
                clearance=clearance(env.pose,moving_objects(world,env.steps*env.dt),world['limits']).amin(-1),
                failed=env.failed.clone(),passed=env.passed.clone(),true_arrival=env.true_arrival.clone(),
                avoidance_success=env.avoidance_success.clone(),success=env.success.clone(),
                reported=env.reported.clone(),velocity=env.velocity.clone(),lateral=env.lateral.clone(),
                **{k:neural[k] for k in ('travel_drive','locomotor_populations','directional_brake',
                   'fast','adaptation','transient','sustained','release_gate','intent_target','intent_update',
                   'goal_projection','obstacle_projection','body_projection','intent_projection',
                   'fast_input','slow_input','motor_inhibition','goal_alignment','goal_amplitude') if k in neural})
            values.update({k:neural[k] for k in ('intent_goal_retention','effective_goal_projection') if k in neural})
            values.update({k:neural[k] for k in ('local_goal_direction','local_goal_hazard',
                'local_goal_projection_delta','sampled_motor_drive','sampled_motor_inhibition',
                'anticipated_columns','anticipated_brake','motion_reliability','prediction_horizon_s','anticipated_velocity_columns','local_motion_logits') if k in neural})
            for key,value in values.items():trace.setdefault(key,[]).append(value)
    data={key:torch.stack(value) for key,value in data.items()}
    data['states']=tuple(torch.stack(s) for s in states)
    if diagnostics:data['diagnostics']={k:torch.stack(v) for k,v in trace.items()}
    metrics=env.metrics();metrics['active_proxy_transitions']=int(data['valid'].sum())
    return data,metrics


def ppo_update(model,optimizer,data,generator,window=32,epochs=3,sequence_batch=256,max_backtracks=3):
    adv,returns=advantages(data['reward'],data['value'],data['done'],data['valid'])
    active=adv[data['valid']]
    if 'loss_weight' in data:
        weight=data['loss_weight'][data['valid']]
        center=(active*weight).sum()/weight.sum()
        scale=((active-center).square()*weight).sum()/weight.sum()
        adv=(adv-center)/(scale.sqrt()+1e-6)
    else:adv=(adv-active.mean())/(active.std()+1e-6)
    length,batch=data['value'].shape
    def chunks(value):
        # Preserve the final partial sequence. Zero padding is excluded by the
        # valid mask; returns above are computed on the original full episode.
        padding=(-length)%window
        if padding:value=torch.cat((value,value.new_zeros((padding,*value.shape[1:]))))
        return value.reshape(-1,window,batch,*value.shape[2:]).transpose(1,2).flatten(0,1)
    samples={k:chunks(v) for k,v in data.items() if k not in ('states','diagnostics')}
    samples['advantage'],samples['return']=chunks(adv),chunks(returns)
    initial=tuple(s[::window].flatten(0,1) for s in data['states'])
    count=len(samples['ego']);records=[];stopped=False;last_kl=0.;attempts=0;rejected=0;maximum_proposed_kl=0.
    actor_parameters=[p for name,p in model.named_parameters() if not name.startswith('critic.')]
    for _ in range(epochs):
        order=torch.randperm(count,device=data['ego'].device,generator=generator)
        for ids in order.split(sequence_batch):
            valid=samples['valid'][ids]
            if not valid.any():continue
            optimizer.zero_grad(set_to_none=True)
            x={k:v[ids] for k,v in samples.items()}
            weight=x['loss_weight'][valid] if 'loss_weight' in x else torch.ones_like(x['value'][valid])
            def average(value):return (value[valid]*weight).sum()/weight.sum()
            def replay():
                features,_=model.features(x['ego'].flatten(0,1),x['objects'].flatten(0,1))
                features=features.reshape(len(ids),window,*features.shape[1:])
                state=tuple(s[ids] for s in initial);means=[];values=[];intent_logp=[];intent_entropy=[];motor_logp=[]
                for t in range(window):
                    options=dict(intent=x['intent'][:,t]) if 'intent' in x else {}
                    if 'refresh' in x:options['refresh']=x['refresh'][:,t]
                    mean,value,state,neural=model.dynamics(features[:,t],state,**options)
                    means.append(mean);values.append(value)
                    if hasattr(model,'motor_log_prob'):
                        motor_logp.append(model.motor_log_prob(mean,neural,x['latent'][:,t]))
                    if 'intent' in x:
                        intent_logp.append(neural['intent_log_prob']);intent_entropy.append(neural['intent_entropy'])
                mean=torch.stack(means,1);value=torch.stack(values,1)
                distribution=torch.distributions.Normal(mean,model.log_std.exp())
                log_prob=torch.stack(motor_logp,1) if motor_logp else distribution.log_prob(x['latent']).sum(-1)
                entropy=distribution.entropy().sum(-1)
                if intent_logp:
                    log_prob=log_prob+torch.stack(intent_logp,1)
                    entropy=entropy+torch.stack(intent_entropy,1)
                return log_prob,value,entropy
            log_prob,value,entropy=replay()
            log_ratio=log_prob-x['log_prob']
            ratio=log_ratio.exp();a=x['advantage']
            last_kl=float(average(ratio-1.-log_ratio).detach())
            if last_kl>.03:
                stopped=True
                break
            actor=-average(torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a))
            critic=average((value-x['return']).square())
            loss=actor+.25*critic-.005*average(entropy)
            loss.backward()
            grad=nn.utils.clip_grad_norm_(actor_parameters,.5,error_if_nonfinite=True)
            value_grad=nn.utils.clip_grad_norm_(model.critic.parameters(),5.,error_if_nonfinite=True)
            if max_backtracks:
                original=deepcopy(model.state_dict());optimizer_state=deepcopy(optimizer.state_dict())
                rates=[g['lr'] for g in optimizer.param_groups]
            for attempt in range(max_backtracks+1):
                if max_backtracks:
                    if attempt:
                        model.load_state_dict(original);optimizer.load_state_dict(deepcopy(optimizer_state))
                    for group,rate in zip(optimizer.param_groups,rates):group['lr']=rate*(.5**attempt)
                optimizer.step();attempts+=1
                with torch.no_grad():
                    model.log_std.clamp_(-3.,.2)
                    if isinstance(model,FlyIntentNetwork):model.intent_log_std.clamp_(-3.,.2)
                    if not max_backtracks:break
                    proposed_logp,_,_=replay()
                    proposed=proposed_logp-x['log_prob']
                    proposed_kl=float(average(proposed.exp()-1.-proposed))
                maximum_proposed_kl=max(maximum_proposed_kl,proposed_kl)
                if proposed_kl<=.03:
                    last_kl=proposed_kl
                    break
                rejected+=1
            else:
                model.load_state_dict(original);optimizer.load_state_dict(deepcopy(optimizer_state))
                stopped=True
            if max_backtracks:
                for group,rate in zip(optimizer.param_groups,rates):group['lr']=rate
            if stopped:break
            records.append((float(actor.detach()),float(critic.detach()),last_kl,float(grad),float(value_grad)))
        if stopped:break
    return dict(optimizer_steps=len(records),optimizer_attempts=attempts,rejected_optimizer_attempts=rejected,
                actor_loss=sum(r[0] for r in records)/len(records) if records else None,
                value_loss=sum(r[1] for r in records)/len(records) if records else None,last_approximate_kl=last_kl,
                maximum_proposed_kl=maximum_proposed_kl if max_backtracks else None,
                stopped_on_kl=stopped,maximum_gradient_norm=max((r[3] for r in records),default=0.),
                maximum_value_gradient_norm=max((r[4] for r in records),default=0.))


def training_world(batch,device,generator,phase,calibration,difficulty=1.):
    if phase=='static_sequence':return static_sequence_world(batch,device,generator,calibration,difficulty)
    if phase in ('arrival_fixed','single_fixed'):
        return single_obstacle_world(batch,device,generator,calibration,arrival_only=phase=='arrival_fixed')
    if phase=='fly':return intention_world(batch,device,generator,calibration,difficulty)
    world=sample_world(batch,device,generator,phase,calibration)
    if difficulty<1.:
        actors=world['actors']
        barriers=(world['subtask'][:,None]>=2)&(actors[...,7]>0)&(actors[...,8]<.5)
        height=.6+difficulty*(actors[...,9]-.6)
        # Change only task geometry. Outer ends remain attached to map limits;
        # no opening center, passage side, milestone or action enters the policy.
        actors[...,9]=torch.where(barriers,height,actors[...,9])
        actors[...,1]=torch.where(barriers,actors[...,1].sign()*(2.8-height),actors[...,1])
        actors[...,4]=actors[...,8:10].norm(dim=-1)
    return world


def static_sequence_world(batch,device,generator,calibration,difficulty=1.):
    """Fixed mirrored development sequences, including all four/five encounters.

    Middle starts expose later decisions but are reported separately. Only
    observed geometry reaches the policy; counts and passage labels do not.
    """
    world=sample_world(batch,device,generator,'motor',calibration)
    rows=torch.arange(batch,device=device)
    # Half the batch starts a complete four/five-obstacle task.
    group=torch.bucketize((rows+.5)/batch,torch.tensor([.125,.25,.375,.625,.875],device=device))
    count=torch.tensor([0,1,2,4,5,5],device=device)[group]
    side=torch.where(rows%2==0,1.,-1.)
    slots=torch.arange(5,device=device)[None]
    actors=torch.zeros(batch,5,11,device=device)
    spacing=2.8
    actors[:,:,0]=spacing*(slots+1)
    half=.65+.8*difficulty
    actors[:,:,1]=side[:,None]*((-1.)**slots)*(2.8-half)
    actors[:,:,8]=.22;actors[:,:,9]=half
    single=group==1
    actors[single,0,1]=.04*side[single];actors[single,0,9]=.45
    actors[:,:,7]=(slots<count[:,None]).float();actors[:,:,4]=actors[:,:,8:10].norm(dim=-1)
    length=spacing*(count+1)
    length=torch.where(group==0,torch.full_like(length,4.8),length)
    pose=world['pose'];pose.zero_()
    pose[group==0,0]=4.25
    middle=group==5
    passed=1+rows[middle]%4
    pose[middle,0]=spacing*(passed+.5)
    pose[middle,1]=side[middle]*.4
    pose[middle,2]=side[middle]*.2
    world.update(actors=actors,subtask=group,subtask_names=STATIC_SUBTASKS,barrier_count=count,
        barrier_course_start=torch.zeros_like(pose),
        amplitude=torch.zeros(batch,5,device=device),frequency=torch.zeros(batch,5,device=device),
        angle=torch.zeros(batch,5,device=device),motion_axis=torch.zeros(batch,5,2,device=device),
        track_age=torch.full((batch,5),.16,device=device))
    world['goal']=torch.stack((length,torch.zeros_like(length),torch.zeros_like(length)),-1)
    world['limits']=torch.stack((torch.full_like(length,-1.),length+1.3,
                                torch.full_like(length,-2.8),torch.full_like(length,2.8)),-1)
    return world


def single_obstacle_world(batch,device,generator,calibration,arrival_only=False):
    """Fixed development geometry and its mirror; no route/action supervision.

    Rejoin starts test approach/stop separately and never count as a bypass.
    Body coefficient variation and sensing noise remain explicit in the proxy.
    """
    world=sample_world(batch,device,generator,'motor',calibration)
    names=SINGLE_SUBTASKS[:2] if arrival_only else SINGLE_SUBTASKS
    group=torch.arange(batch,device=device)*len(names)//batch
    world['subtask']=group;world['subtask_names']=names
    world['pose'].zero_();world['goal'][:]=world['pose'].new_tensor([4.8,0.,0.])
    world['limits'][:]=world['pose'].new_tensor([-1.,6.1,-2.8,2.8])
    world['actors'].zero_();world['amplitude'].zero_();world['track_age'].fill_(.16)
    world['pose'][group==1,0]=4.25
    obstacle=group>=2;side=torch.where(group%2==0,1.,-1.)
    world['actors'][obstacle,0,0]=2.4
    world['actors'][obstacle,0,1]=.04*side[obstacle]
    world['actors'][obstacle,0,7]=1.
    world['actors'][obstacle,0,8:10]=world['pose'].new_tensor([.22,.45])
    world['actors'][:,:,4]=world['actors'][:,:,8:10].norm(dim=-1)
    rejoin=group>=4
    world['pose'][rejoin,0]=3.2;world['pose'][rejoin,1]=.85*side[rejoin]
    world['barrier_count']=obstacle.long()
    world['barrier_course_start']=torch.zeros_like(world['pose'])
    return world


def intention_world(batch,device,generator,calibration,difficulty=1.):
    """Small developmental mixture; task labels and geometry are never actions."""
    world=sample_world(batch,device,generator,'motor',calibration)
    def uniform(lo,hi,shape):return lo+(hi-lo)*torch.rand(shape,device=device,generator=generator)
    group=torch.arange(batch,device=device)*len(LEARNING_SUBTASKS)//batch
    world['subtask']=group;world['subtask_names']=LEARNING_SUBTASKS
    world['barrier_count']=torch.zeros_like(group)
    actors=world['actors'];actors.zero_();world['amplitude'].zero_()
    # The second near-goal group keeps a real surface beyond a reachable goal.
    # Starts lie on the goal's approach side, including arbitrary body headings.
    near=group==1;goal=world['goal'];pose=world['pose']
    direction=F.normalize(goal[:,:2],dim=-1)
    pose[near,:2]=goal[near,:2]-uniform(.01,.8,(int(near.sum()),1))*direction[near]
    actors[near,0,:2]=goal[near,:2]+direction[near]
    actors[near,0,8:10]=actors.new_tensor([.1,.6])
    actors[near,0,10]=torch.atan2(direction[near,1],direction[near,0])
    actors[near,0,7]=1.
    # Single obstacles, attached barriers, a full pair, a free second encounter,
    # and a crossing object. Mirrored geometry is randomized within each group.
    rows=torch.where(group>=3)[0];kind=group[rows]
    spacing=uniform(2.2,2.6,(len(rows),))
    pair=(kind==5)|(kind==6)
    length=spacing*torch.where(pair,3.,2.)
    goal[rows]=torch.stack((length,torch.zeros_like(length),torch.zeros_like(length)),-1)
    pose[rows]=torch.stack((torch.zeros_like(length),uniform(-.15,.15,(len(rows),)),uniform(-.15,.15,(len(rows),))),-1)
    world['limits'][rows]=torch.stack((torch.full_like(length,-1.),length+1.3,
                                      torch.full_like(length,-2.8),torch.full_like(length,2.8)),-1)
    actors[rows,0,0]=spacing;actors[rows,0,7]=1.
    actors[rows,0,8]=uniform(.18,.25,(len(rows),))
    actors[rows,0,9]=uniform(.35,.6,(len(rows),))
    # Near-symmetry makes sustained choice necessary without prescribing a side.
    actors[rows,0,1]=uniform(-.08,.08,(len(rows),))
    barriers=rows[(kind>=4)&(kind<=6)]
    half=.6+difficulty*(uniform(1.3,1.6,(len(barriers),))-.6)
    side=torch.where(uniform(0.,1.,(len(barriers),))<.5,-1.,1.)
    actors[barriers,0,9]=half;actors[barriers,0,1]=side*(2.8-half)
    world['barrier_count'][rows[kind!=7]]=1
    paired=rows[pair]
    actors[paired,1]=actors[paired,0]
    actors[paired,1,0]*=2.;actors[paired,1,1]*=-1.
    world['barrier_count'][paired]=2
    middle=rows[kind==6]
    pose[middle,0]=1.5*actors[middle,0,0]
    pose[middle,1]=uniform(-1.3,1.3,(len(middle),))
    pose[middle,2]=uniform(-1.,1.,(len(middle),))
    crossing=rows[kind==7]
    actors[crossing,0,1]=0.;actors[crossing,0,9]=.25
    world['amplitude'][crossing,0]=uniform(.8,1.2,(len(crossing),))
    world['frequency'][crossing,0]=uniform(.4,.8,(len(crossing),))
    world['motion_axis'][crossing,0]=actors.new_tensor([0.,1.])
    actors[:,:,4]=actors[:,:,8:10].norm(dim=-1)
    world['barrier_course_start']=torch.zeros_like(pose)
    return world


def train(folder,updates=60,batch=128,steps=384,warmup=0,seed=89101,device='cuda',resume=None,phase='arrival_fixed',curriculum=False,architecture='fly_circuit_v3',intent_exploration='renewal',response_calibration=None,cases_file=None,focus_episodes=None,mixed_phase_span=1.):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(seed)
    generator=torch.Generator(device=device).manual_seed(seed+1)
    calibration_path=Path(response_calibration) if response_calibration else Path(__file__).with_name('models')/'response.json'
    calibration=load_response(calibration_path)
    network={'fly_circuit_v17':FlyAdaptiveBodyNetwork,'fly_circuit_v16':FlyTurningBodyNetwork,'fly_circuit_v15':FlyFrontalMotionNetwork,'fly_circuit_v14':FlyBoundaryFieldNetwork,'fly_circuit_v13':FlyTopographicMotionNetwork,'fly_circuit_v12':FlyGoalMemoryNetwork,'fly_circuit_v11':FlyNormalizedMotionNetwork,'fly_circuit_v10':FlyBodyFieldNetwork,'fly_circuit_v9':FlyMotionDirectionNetwork,'fly_circuit_v8':FlyIntendedMotionNetwork,'fly_circuit_v6':FlyPredictiveNavigationNetwork,'fly_circuit_v5':FlyLocalGoalNetwork,'fly_circuit_v4':FlyIntentCompetitionNetwork,'fly_circuit_v3':FlyIntentNetwork,'fly_circuit_v2':FlyNavigationNetwork,
             'spatial_turn_v1':SpatialTurnNetwork,'directional_gru_v1':DirectionalGRUNetwork,'directional_gru_v2':BodyAwareGRUNetwork}[architecture]
    model=(model_from_checkpoint(torch.load(resume,map_location='cpu',weights_only=True)) if resume else network()).to(device)
    mixed_worlds=None
    if phase=='mixed_sequence':
        from channel_competition.mixed_training import MixedSequenceWorlds
        mixed_worlds=MixedSequenceWorlds(cases_file,focus_episodes,device,mixed_phase_span)
    def optimizer_for(rate):
        if hasattr(model,'anticipation'):
            return torch.optim.Adam([dict(params=[p for name,p in model.named_parameters() if not name.startswith('anticipation.')],lr=rate),
                                     dict(params=model.anticipation.parameters(),lr=.003)])
        return torch.optim.Adam(model.parameters(),lr=rate)
    optimizer=optimizer_for(.0015 if warmup else 3e-4)
    protocol=dict(architecture=model.architecture,seed=seed,updates=updates,batch=batch,steps=steps,warmup=warmup,
        device=device,resume=str(resume) if resume else None,phase=phase,calibration=calibration,
        response_calibration=str(calibration_path),
        opening_curriculum=curriculum,
        curriculum_schedule=('Static sequence half-height .65+.8*difficulty; full 4/5 starts occupy half the batch; fixed mirrors'
            if phase=='static_sequence' else 'Barrier half-height .6 + difficulty*(original-.6)')+'; difficulty .45 to 1 over updates-20; final 20 updates full geometry when enabled',
        recurrent_window=32,ppo_epochs=3,sequence_batch=256,discount=.999,gae_lambda=1.,
        warmup_learning_rate=.0015,ppo_learning_rate=.0003,
        anticipation_learning_rate=.003 if hasattr(model,'anticipation') else None,
        value_gradient='Detached actor activity; value head updates cannot change policy encoders or recurrence',
        exploration=('Sample learned persistent intention and motor exploration; v5 noise precedes goal amplitude/braking and PPO includes the transform Jacobian; entropy regularizes upstream noise; critic sees pre-choice state'
                     if isinstance(model,FlyIntentNetwork) else 'Independent motor latent Gaussian every neural update'),
        intent_exploration=intent_exploration,
        random_streams='World/minibatch root plus independent environment, intention and motor generators per collection; policy sampling cannot consume sensory innovations',
        renewal_likelihood='Bernoulli update event plus Gaussian new intention only on update; retained intention is unchanged. v5 deployment uses the same renewal policy without motor noise; older models use conditional means.',
        intention=('Signed recurrent state, learned target and .15-2 s evidence-dependent time constant; v5 initializes hazard-sensitive updating; initial stationary std exp(-.4), motor std exp([-1.8,-2.3]); execution semantics are specified in renewal_likelihood'
                   if isinstance(model,FlyIntentNetwork) else None),
        update_limit='Check approximate KL .03 before and after each update; restore model and Adam state on rejection, at most three half-rate retries. Actor/value gradient clips .5/5 separately.',
        authority='No teacher route or action, masks, safety override or terminal takeover',
        success_mode='obstacle_clearance',arrival_mode=ARRIVAL_MODE,arrival_radius_m=GOAL_MARKER_RADIUS_M,
        reward='2*distance progress - .01 time - .1*relu(.2-gap) - .005*action change squared; +12 safe obstacle-region clearance, -8 proxy penetration or map crossing. Goal entry is diagnostic only; the 5 cm buffer never terminates an episode.',
        horizon='Finite task deadline, zero terminal value; returns cross every recurrent gradient window',
        selection='Last scheduled update; deployment development probe is reported, not used to select weights',
        sensing='Same delayed tracks / rectangular surface visibility / filtered XY velocity as existing proxy; heading_std feature uniform .03-.25, heading noise .012 rad',
        mixed_curriculum=mixed_worlds.description() if mixed_worlds is not None else None,
        cases_file=str(cases_file) if cases_file else None,focus_episodes=str(focus_episodes) if focus_episodes else None,
        scope='Exploration using synthetic planar training; physical outcomes evaluated separately',currency_cost=None)
    save_json(folder/'protocol.json',protocol)
    source=folder/'source';source.mkdir()
    for name in ('fly_navigation.py','gru_navigation.py','spatial_navigation.py','spatial_training.py','bio_training.py','bio_navigation.py','mixed_training.py'):
        shutil.copy2(Path(__file__).with_name(name),source/name)
    history=[];started=time.perf_counter();transitions=0;active_transitions=0;optimizer_steps=0;rejected_attempts=0
    if mixed_worlds is not None:
        probe_generator=torch.Generator(device=device).manual_seed(seed+1000)
        world=mixed_worlds.sample(128,probe_generator,calibration)
        _,metrics=collect(model,world,steps,probe_generator,stochastic=False)
        save_json(folder/'initial_development_probe.json',metrics)
        print('initial_mixed_development',json.dumps(metrics),flush=True)
    for update in range(warmup+updates):
        if update<warmup:
            world=sample_world(batch,device,generator,'motor',calibration)
            optimizer.zero_grad(set_to_none=True)
            loss,metrics=rollout(model,world,96,generator,gradient_window=32)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step();optimizer_steps+=1;transitions+=batch*96
            stage='motor_bootstrap'
        else:
            if update==warmup:
                torch.save(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict()),folder/'before_ppo.pt')
                optimizer=optimizer_for(3e-4)
            difficulty=min(1.,.45+.55*(update-warmup)/max(1,updates-20)) if curriculum else 1.
            world=(mixed_worlds.sample(batch,generator,calibration) if mixed_worlds is not None else
                   training_world(batch,device,generator,phase,calibration,difficulty))
            data,metrics=collect(model,world,steps,generator,intent_exploration=intent_exploration)
            learning=ppo_update(model,optimizer,data,generator)
            optimizer_steps+=learning['optimizer_attempts'];rejected_attempts+=learning['rejected_optimizer_attempts']
            metrics.update(learning,difficulty=difficulty)
            transitions+=batch*steps;stage='recurrent_ppo'
        active_transitions+=metrics['active_proxy_transitions']
        history.append(dict(update=update+1,stage=stage,**metrics))
        if update==0 or (update+1)%10==0 or update+1==warmup+updates:
            elapsed=time.perf_counter()-started
            training=dict(new_optimizer_steps=optimizer_steps,rejected_optimizer_attempts=rejected_attempts,
                accepted_optimizer_steps=optimizer_steps-rejected_attempts,collection_updates=max(0,update+1-warmup),
                warmup_updates=min(update+1,warmup),proxy_transitions=transitions,active_proxy_transitions=active_transitions,
                wall_seconds=elapsed,seed=seed,physical_episodes=0,currency_cost=None)
            torch.save(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict(),training=training),folder/'controller.pt')
            save_json(folder/'learning.json',history);save_json(folder/'completion.json',training)
            print(update+1,stage,'safe',{k:round(v['proxy_arrival_fraction'],3) for k,v in metrics['subtasks'].items()},
                  'distance',round(metrics['mean_final_distance_m'],3),'wall_s',round(elapsed,1),flush=True)
    probe_generator=torch.Generator(device=device).manual_seed(seed+1000)
    world=(mixed_worlds.sample(128,probe_generator,calibration) if mixed_worlds is not None else
           training_world(128,device,probe_generator,phase,calibration))
    _,metrics=collect(model,world,steps,probe_generator,stochastic=False)
    save_json(folder/'development_probe.json',metrics)
    print('deployment_development',json.dumps(metrics),flush=True)
    return folder/'controller.pt'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--updates',type=int,default=60)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--steps',type=int,default=384)
    parser.add_argument('--warmup',type=int,default=0)
    parser.add_argument('--seed',type=int,default=89101)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--architecture',choices=('directional_gru_v2','directional_gru_v1','fly_circuit_v17','fly_circuit_v16','fly_circuit_v15','fly_circuit_v14','fly_circuit_v13','fly_circuit_v12','fly_circuit_v11','fly_circuit_v10','fly_circuit_v9','fly_circuit_v8','fly_circuit_v6','fly_circuit_v5','fly_circuit_v4','fly_circuit_v3','fly_circuit_v2','spatial_turn_v1'),default='fly_circuit_v3',
                        help='New run architecture; --resume instead uses the architecture saved in its checkpoint')
    parser.add_argument('--phase',choices=('motor','avoid','full','turning','turning_pair','fly','arrival_fixed','single_fixed','static_sequence','mixed_sequence'),default='arrival_fixed')
    parser.add_argument('--opening-curriculum',action='store_true')
    parser.add_argument('--intent-exploration',choices=('renewal','gaussian'),default='renewal')
    parser.add_argument('--response-calibration',type=Path,help='Optional declared proxy calibration; never changes the frozen body policy')
    parser.add_argument('--cases-file',type=Path,help='Mixed curriculum scene specifications')
    parser.add_argument('--focus-episodes',type=Path,help='Existing physical episode summaries, used only for reset states and case weights')
    parser.add_argument('--mixed-phase-span',type=float,default=1.,help='Seconds of environment start-phase variation in full mixed training episodes')
    args=parser.parse_args()
    if args.steps%32:parser.error('--steps must be a multiple of the 32-step recurrent window')
    if args.phase=='mixed_sequence' and (args.cases_file is None or args.focus_episodes is None):
        parser.error('mixed_sequence requires --cases-file and --focus-episodes')
    train(args.output,args.updates,args.batch,args.steps,args.warmup,args.seed,args.device,args.resume,args.phase,args.opening_curriculum,args.architecture,args.intent_exploration,args.response_calibration,args.cases_file,args.focus_episodes,args.mixed_phase_span)


if __name__=='__main__':main()
