"""Train direct split-population control through a differentiable robot proxy.

Synthetic training worlds are explicitly distinct from MuJoCo validation.
Future actor states enter the training loss/plant only. The network receives
current noisy, aged track estimates, never phase, time, future motion or an
existing planner's chosen action. No trajectory solver teaches the network.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F
from common.experiment import save_json
from channel_competition.bio_navigation import BioParameters, SplitNavigationNetwork, encode_observation, checkpoint_parameters


def sample_world(batch, device, generator, phase, calibration=None):
    def uniform(lo, hi, shape):
        return lo+(hi-lo)*torch.rand(shape, device=device, generator=generator)
    lo,hi = (1.2,3.) if phase=='motor' else (3.5,6.) if phase=='avoid' else (7.5,9.)
    length = uniform(lo,hi,(batch,))
    goal = torch.stack((length, torch.zeros_like(length), torch.zeros_like(length)), -1)
    pose = torch.stack((torch.zeros_like(length), uniform(-.35,.35,(batch,)), uniform(-.4,.4,(batch,))), -1)
    # Precise arrival is learned by this same policy, including reverse correction.
    near = torch.arange(batch, device=device) < batch//3
    radius = uniform(.01, .8, (batch,))
    angle = uniform(-np.pi,np.pi,(batch,))
    near_xy = goal[:,:2]+radius[:,None]*torch.stack((angle.cos(), angle.sin()),-1)
    near_xy[:,0]=torch.minimum(near_xy[:,0],goal[:,0]+.12)
    pose = torch.cat((torch.where(near[:,None], near_xy, pose[:,:2]),
                      torch.where(near, uniform(-1.,1.,(batch,)),pose[:,2])[:,None]),-1)
    limits = torch.stack((torch.full_like(length,-1.), length+1.3,
                          torch.full_like(length,-2.8), torch.full_like(length,2.8)), -1)
    actors = torch.zeros(batch,4,8,device=device)
    actors[:,:2,0] = length[:,None]*torch.tensor([.38,.67],device=device)
    actors[:,:2,1] = uniform(-.45,.45,(batch,2))
    actors[:,:2,4] = torch.tensor([.378,.441],device=device)
    actors[:,:2,7] = 1.
    actors[near,:,7] = 0.
    if phase=='motor': actors[:,:,7]=0.
    frequency = uniform(.25,.65,(batch,2))
    amplitude = uniform(.7,1.9,(batch,2))
    dynamic = uniform(0.,1.,(batch,2)) < (.5 if phase=='full' else .3)
    amplitude *= dynamic
    angle0 = uniform(-np.pi,np.pi,(batch,2))
    result=dict(pose=pose, goal=goal, limits=limits, actors=actors, amplitude=amplitude,
        frequency=frequency, angle=angle0, lag=uniform(.15,.4,(batch,2)),
        gain=uniform(.8,1.15,(batch,2)), bias=uniform(-.015,.015,(batch,2)),
        track_age=uniform(.08,.24,(batch,4)), near=near)
    if calibration:
        for key,lo,hi in (('lag',.8,1.2),('gain',.9,1.1)):
            center=torch.tensor(calibration[key],device=device)
            result[key]=center*uniform(lo,hi,(batch,2))
        result['bias']=torch.tensor(calibration['bias'],device=device)+uniform(-1.,1.,(batch,2))*torch.tensor(calibration['residual_std'],device=device)
    return result


def moving_objects(world, t):
    actors=world['actors'].clone()
    angle=world['angle']+world['frequency']*t
    actors[:,:2,1]=world['actors'][:,:2,1]+world['amplitude']*angle.sin()
    actors[:,:2,3]=world['amplitude']*world['frequency']*angle.cos()
    return actors


def clearance(pose, actors, limits):
    delta=actors[...,:2]-pose[:,None,:2]
    c,s=pose[:,2].cos()[:,None],pose[:,2].sin()[:,None]
    local=torch.stack((delta[...,0]*c+delta[...,1]*s,-delta[...,0]*s+delta[...,1]*c),-1)
    # Same robot footprint as the physical evaluation, circular track geometry.
    from common.go2w.geometry import FOOTPRINT
    half=torch.as_tensor(FOOTPRINT,device=pose.device,dtype=pose.dtype)
    gap=(local.abs()-half).clamp_min(0.)
    object_gap=torch.sqrt(gap.square().sum(-1)+1e-8)-actors[...,4]
    object_gap=torch.where(actors[...,7]>0,object_gap,torch.full_like(object_gap,10.))
    extent=torch.stack((c[:,0].abs()*half[0]+s[:,0].abs()*half[1],
                        s[:,0].abs()*half[0]+c[:,0].abs()*half[1]),-1)
    boundary=torch.stack((pose[:,0]-extent[:,0]-limits[:,0],limits[:,1]-pose[:,0]-extent[:,0],
                          pose[:,1]-extent[:,1]-limits[:,2],limits[:,3]-pose[:,1]-extent[:,1]),-1)
    return torch.cat((object_gap,boundary),-1)


def rollout(model, world, steps, generator, noise=True):
    batch=len(world['pose']);device=world['pose'].device;dt=model.p.step_s
    pose=world['pose'];velocity=torch.zeros(batch,2,device=device)
    previous=velocity.clone();state=model.initial(batch,device)
    totals={k:torch.zeros((),device=device) for k in ('progress','collision','boundary','settle','smooth')}
    minimum=torch.full((batch,),10.,device=device)
    peak_risk=torch.zeros(batch,device=device)
    memory=torch.zeros_like(world['actors']);ages=torch.zeros(batch,4,device=device)
    for k in range(steps):
        actors=moving_objects(world,k*dt)
        observations=actors.clone()
        # A causal constant-velocity track estimate with finite age; random errors
        # model sensing imperfections. Actual future positions are not features.
        age=world['track_age']
        old=moving_objects(world,k*dt-age[:,:2].mean(1,keepdim=True))
        observations[:,:,:2]=old[:,:,:2]+old[:,:,2:4]*age[:,:,None]
        observations[:,:,2:4]=old[:,:,2:4]
        observations[:,:,5]=age
        observations[:,:,6]=.035
        if model.p.raw_tracks:
            visible=(torch.linalg.vector_norm(actors[...,:2]-pose[:,None,:2],dim=-1)<5.)&(actors[...,7]>0)
            # Missing input retains the last observation and its age. No future
            # occupancy extrapolation or action restriction is imposed.
            memory=torch.where(visible[...,None],old,memory)
            ages=torch.where(visible,age,ages+dt)
            observations=memory.clone();observations[:,:,5]=ages
            observations[:,:,6]=.035
        if noise:
            observations[:,:,:4]=observations[:,:,:4]+torch.randn(observations[:,:,:4].shape,
                generator=generator,device=device)*torch.tensor([.025,.025,.07,.07],device=device)
        sensed=pose
        if noise:sensed=pose+torch.randn(pose.shape,device=device,generator=generator)*torch.tensor([.002,.002,.012],device=device)
        measured=velocity+(torch.randn(velocity.shape,device=device,generator=generator)*.02 if noise else 0.)
        ego,obj=encode_observation(sensed,measured,world['goal'],world['limits'],observations,
            previous,torch.full((batch,),.03,device=device),model.p.multiscale_goal)
        command,state,_=model.step(ego,obj,state)
        velocity=velocity+(1.-torch.exp(-dt/world['lag']))*(command*world['gain']+world['bias']-velocity)
        heading=pose[:,2]+velocity[:,1]*dt
        xy=pose[:,:2]+velocity[:,:1]*dt*torch.stack((heading.cos(),heading.sin()),-1)
        pose=torch.cat((xy,heading[:,None]),-1)
        distance=torch.sqrt((xy-world['goal'][:,:2]).square().sum(-1)+1e-6)
        gaps=clearance(pose,moving_objects(world,(k+1)*dt),world['limits'])
        minimum=torch.minimum(minimum,gaps.min(-1).values.detach())
        totals['progress']+=distance.mean()
        risk=(F.softplus((.22-gaps[:,:4])*10.)/10.).square().max(-1).values
        totals['collision']+=risk.mean()
        peak_risk=torch.maximum(peak_risk,risk)
        totals['boundary']+=F.softplus((.12-gaps[:,4:])*10.).square().mean()/100.
        close=torch.exp(-distance.square()/.015)
        motion=velocity[:,0].square()
        totals['settle']+=(close*motion).mean()
        totals['smooth']+=(command-previous).square().mean()
        previous=command
    final=torch.sqrt((pose[:,:2]-world['goal'][:,:2]).square().sum(-1)+1e-6)
    parts={key:value/steps for key,value in totals.items()}
    parts['final']=final.mean()
    parts['precision']=(final/(.08+final)).mean()
    parts['peak_risk']=peak_risk.mean()
    loss=(.35*parts['progress']+2.*parts['final']+parts['precision']+
          100.*parts['collision']+20.*parts['peak_risk']+30.*parts['boundary']+
          .4*parts['settle']+.15*parts['smooth'])
    metrics={k:float(v.detach()) for k,v in parts.items()}
    arrived=(final.detach()<.05)&(minimum>=.05)
    arrived&=velocity[:,0].detach().abs()<.04
    metrics.update(loss=float(loss.detach()),collision_fraction=float((minimum<0).float().mean()),
        mean_final_distance_m=float(final.detach().mean()),proxy_arrival_fraction=float(arrived.float().mean()))
    return loss,metrics


def fit_response(folder):
    """Offline identification from completed development runs, never validation."""
    folder=Path(folder)
    protocol=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    if protocol.get('independent'):raise ValueError('Fixed validation cannot be used to fit the training plant')
    x=[[],[]];y=[[],[]];sources=[]
    for row in json.loads((folder/'episodes.json').read_text(encoding='utf-8')):
        if row['collision']:continue
        sources.append(row['source'])
        with np.load(row['source']) as a:
            for i in range(5,len(a['time']),5):
                if a['tilt'][i]>.15:continue
                for j in range(2):
                    x[j].append([a['true_twist'][i-5,j],a['command'][i-4:i+1,j].mean(),1.])
                    y[j].append(a['true_twist'][i,j])
    result=dict(lag=[],gain=[],bias=[],residual_std=[],coefficients=[],sources=sources,
        scope='Offline development identification; true motion targets never become online controller inputs',
        randomization='lag 0.8-1.2 times fitted; gain 0.9-1.1; bias plus/minus one fitted residual standard deviation')
    for xx,yy in zip(x,y):
        xx=np.asarray(xx);yy=np.asarray(yy)
        coeff=np.linalg.lstsq(xx,yy,rcond=None)[0]
        if not 0.<coeff[0]<1.:raise ValueError('Observed response does not support this first-order training proxy')
        result['coefficients'].append(coeff.tolist());result['lag'].append(float(-.1/np.log(coeff[0])))
        result['gain'].append(float(coeff[1]/(1-coeff[0])));result['bias'].append(float(coeff[2]/(1-coeff[0])))
        result['residual_std'].append(float(np.std(yy-xx@coeff)))
    return result


def train(folder, epochs=240, batch=48, seed=71601, resume=None, phase=None, steps=None, device='cpu', calibration_folder=None,
          response_calibration=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(seed)
    generator=torch.Generator(device=device).manual_seed(seed+1)
    model=SplitNavigationNetwork(BioParameters(multiscale_goal=True,raw_tracks=True)).to(device)
    calibration=(fit_response(calibration_folder) if calibration_folder else
                 json.loads(Path(response_calibration or Path(__file__).with_name('models')/'response.json').read_text(encoding='utf-8')))
    inherited_updates=0
    if resume:
        previous=torch.load(resume,map_location=device,weights_only=True)
        model=SplitNavigationNetwork(checkpoint_parameters(previous)).to(device)
        model.load_state_dict(previous['model']);inherited_updates=previous['training']['gradient_updates']
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    protocol=dict(seed=seed,epochs=epochs,batch=batch,device=device,parameters=asdict(model.p),
        phase=phase,steps=steps,resume=str(resume) if resume else None,
        source='synthetic differentiable unicycle proxy with response, sensor error and moving objects',
        authority='direct speed/yaw; no public planner teacher, mask, fallback or safety shield',
        curriculum='motor first quarter (40 steps); avoidance second/third quarters (90 steps); full final quarter (180 steps)',
        checkpoint_selection='last scheduled update; no physical validation selection',
        biological_status='split attractor inspired; learned encoders/readout and robot losses are engineering extensions',
        calibration=calibration,arrival_mode='point_stop',
        learning_rate=.003,loss_weights=dict(progress=.35,final=2.,precision=1.,collision=100.,peak_risk=20.,boundary=30.,settle=.4,smooth=.15),
        settle_target='forward speed only; no final heading, yaw-rate or dwell objective',
        currency_cost=None)
    save_json(folder/'protocol.json',protocol)
    sources=folder/'source';sources.mkdir()
    for name in ('bio_training.py','bio_navigation.py'):
        shutil.copy2(Path(__file__).with_name(name),sources/name)
    started=time.perf_counter();history=[];transitions=0
    for epoch in range(epochs):
        current=phase or ('motor' if epoch<epochs//4 else 'avoid' if epoch<3*epochs//4 else 'full')
        horizon=steps or dict(motor=40,avoid=90,full=180)[current]
        world=sample_world(batch,device,generator,current,calibration)
        optimizer.zero_grad(set_to_none=True)
        loss,metrics=rollout(model,world,horizon,generator)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step();transitions+=batch*horizon
        history.append(dict(update=epoch+1,phase=current,**metrics))
        if (epoch+1)%10==0 or epoch==0 or epoch+1==epochs:
            elapsed=time.perf_counter()-started
            print(epoch+1,current,'loss',round(metrics['loss'],4),'distance',round(metrics['mean_final_distance_m'],3),
                  'contact',round(metrics['collision_fraction'],3),'wall_s',round(elapsed,1),flush=True)
            save_json(folder/'learning.json',history)
            training=dict(gradient_updates=inherited_updates+epoch+1,new_gradient_updates=epoch+1,
                proxy_transitions=transitions,proxy_simulated_seconds=transitions*model.p.step_s,
                physical_episodes=0,wall_seconds=elapsed,currency_cost=None,seed=seed,arrival_mode='point_stop')
            torch.save(dict(parameters=asdict(model.p),model=model.cpu().state_dict(),training=training),folder/'controller.pt')
            model.to(device)
    save_json(folder/'completion.json',training)
    return folder/'controller.pt'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=240)
    parser.add_argument('--batch',type=int,default=48)
    parser.add_argument('--seed',type=int,default=71601)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--phase',choices=('motor','avoid','full'))
    parser.add_argument('--steps',type=int)
    parser.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    calibration=parser.add_mutually_exclusive_group()
    calibration.add_argument('--calibration-development',type=Path)
    calibration.add_argument('--response-calibration',type=Path,help='Fitted response JSON; defaults to the bundled development calibration.')
    args=parser.parse_args()
    train(args.output,args.epochs,args.batch,args.seed,args.resume,args.phase,args.steps,args.device,args.calibration_development,args.response_calibration)


if __name__=='__main__':main()
