"""Train direct split-population control through a differentiable robot proxy.

Synthetic training worlds are explicitly distinct from MuJoCo validation.
Future actor states enter the training loss/plant only. The network receives
current noisy, aged track estimates, never phase, time, future motion or an
existing planner's chosen action. No trajectory solver teaches the network.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from common.go2.response import load_response
from common.go2.base import require_go2_record
from common.go2.completion import ARRIVAL_MODE, GOAL_MARKER_RADIUS_M, goal_reached, obstacle_region_cleared
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F
from common.experiment import save_json
from channel_competition.bio_navigation import BioParameters, SplitNavigationNetwork, encode_observation, checkpoint_parameters

LOSS_WEIGHTS = dict(progress=.35, final=2., precision=1., collision=100., peak_risk=20.,
    boundary=100., settle=0., terminal_motion=0., smooth=.1, motor_saturation=.005, motor_effort=.02)
SUBTASKS = ('near_goal', 'ordinary', 'turning_start', 'turning_middle')


def sample_world(batch, device, generator, phase, calibration=None):
    def uniform(lo, hi, shape):
        return lo+(hi-lo)*torch.rand(shape, device=device, generator=generator)
    lo,hi = (1.2,3.) if phase=='motor' else (3.5,6.) if phase=='avoid' else (7.5,9.)
    length = uniform(lo,hi,(batch,))
    direction = uniform(-np.pi, np.pi, (batch,))
    along = torch.stack((direction.cos(), direction.sin()), -1)
    across = torch.stack((-direction.sin(), direction.cos()), -1)
    goal = torch.cat((length[:, None]*along, torch.zeros(batch,1,device=device)), -1)
    pose = torch.cat((uniform(-.25,.25,(batch,1))*across,
                      (direction+uniform(-.7,.7,(batch,)))[:,None]), -1)
    # Precise arrival is learned by this same policy, including reverse correction.
    near = torch.arange(batch, device=device) < batch//4
    subtask=torch.where(near,0,1)
    radius = uniform(.01, .8, (batch,))
    angle = uniform(-np.pi,np.pi,(batch,))
    near_xy = goal[:,:2]+radius[:,None]*torch.stack((angle.cos(), angle.sin()),-1)
    pose = torch.cat((torch.where(near[:,None], near_xy, pose[:,:2]),
                      torch.where(near, direction+uniform(-np.pi,np.pi,(batch,)),pose[:,2])[:,None]),-1)
    margin=uniform(2.,3.,(batch,2))
    low=torch.minimum(goal[:,:2],torch.zeros_like(goal[:,:2]))-margin
    high=torch.maximum(goal[:,:2],torch.zeros_like(goal[:,:2]))+margin
    limits = torch.stack((low[:,0],high[:,0],low[:,1],high[:,1]), -1)
    actors = torch.zeros(batch,4,11,device=device)
    count=torch.randint(0,5,(batch,),device=device,generator=generator)
    slot=torch.arange(4,device=device)[None]
    fraction=(slot+1.+uniform(-.3,.3,(batch,4)))/(count[:,None]+1.)
    lateral=uniform(-.9,.9,(batch,4))
    # Layouts include alternating-side sequences, not just two fixed encounters.
    alternating=torch.arange(batch,device=device)%2==0
    side=torch.where(uniform(0.,1.,(batch,1))<.5,-1.,1.)
    lateral=torch.where(alternating[:,None],side*((-1.)**slot)*uniform(.2,.75,(batch,4)),lateral)
    actors[:,:,:2]=length[:,None,None]*fraction[:,:,None]*along[:,None]+lateral[:,:,None]*across[:,None]
    actors[:,:,8:10]=uniform(.16,.32,(batch,4,2))
    actors[:,:,10]=uniform(-np.pi,np.pi,(batch,4))
    actors[:,:,4] = actors[:,:,8:10].norm(dim=-1)
    actors[:,:,7] = (slot<count[:,None]).float()
    # Thin geometry beyond a goal is traversable up to the target. Its
    # circumcircle must not turn that free target into a fictitious obstacle.
    cap=(uniform(0.,1.,(batch,))<.25)&(~near)
    actors[cap,3,:2]=goal[cap,:2]+uniform(.8,1.1,(batch,1))[cap]*along[cap]
    actors[cap,3,8]=uniform(.05,.12,(batch,))[cap]
    actors[cap,3,9]=uniform(.6,1.,(batch,))[cap]
    actors[cap,3,10]=direction[cap]
    actors[cap,3,4]=actors[cap,3,8:10].norm(dim=-1)
    actors[cap,3,7]=1.
    actors[near,:,7] = 0.
    if phase=='motor': actors[:,:,7]=0.
    turning = torch.zeros(batch, dtype=torch.bool, device=device)
    if phase in ('turning','turning_pair'):
        # Turning uses half alternating passages; the focused pair phase uses
        # three quarters. These are environments, never route targets, action
        # labels or a teacher controller.
        paired=phase=='turning_pair'
        indices = torch.arange(batch//4, batch if paired else 3*batch//4, device=device)
        turning[indices] = True
        subtask[indices]=2
        count_turn = torch.randint(2, 5, (len(indices),), device=device, generator=generator)
        walled = torch.arange(len(indices), device=device)%4 == 0
        if paired:
            count_turn.fill_(2)
            walled=torch.arange(len(indices),device=device)%2==0
        count_turn[walled] = 2
        spacing = uniform(2.4, 2.9, (len(indices),))
        turn_length = spacing*(count_turn+1)+walled*uniform(.5, 2.5, (len(indices),))
        goal[indices] = torch.stack((turn_length, torch.zeros_like(turn_length), torch.zeros_like(turn_length)), -1)
        pose[indices] = torch.stack((torch.zeros_like(turn_length), uniform(-.15,.15,(len(indices),)),
                                    uniform(-.15,.15,(len(indices),))), -1)
        limits[indices] = torch.stack((torch.full_like(turn_length,-1.), turn_length+1.3,
                                      torch.full_like(turn_length,-2.8), torch.full_like(turn_length,2.8)), -1)
        actors[indices] = 0.
        half_y = uniform(1.3, 1.6, (len(indices),4))
        sequence = torch.arange(len(indices),device=device)
        side_turn = torch.where((sequence+sequence//4)%2==0, 1., -1.)[:,None]*((-1.)**slot)
        actors[indices,:,0] = spacing[:,None]*(slot+1.)
        actors[indices,:,1] = side_turn*(2.8-half_y)
        actors[indices,:,8] = uniform(.18,.3,(len(indices),4))
        actors[indices,:,9] = half_y
        actors[indices,:,7] = (slot<count_turn[:,None]).float()
        wall_rows = indices[walled]
        actors[wall_rows,2:4] = 0.
        actors[wall_rows,2:4,0] = turn_length[walled,None]/2.
        actors[wall_rows,2:4,1] = actors.new_tensor([-2.95,2.95])
        actors[wall_rows,2:4,8] = turn_length[walled,None]/2.+1.
        actors[wall_rows,2:4,9] = .15
        actors[wall_rows,2:4,7] = 1.
        actors[indices,:,4] = actors[indices,:,8:10].norm(dim=-1)
        # Free starts between barriers expose later encounters without first
        # requiring a successful full traversal. No reference action is given.
        local_rows = indices[sequence%4>=2]
        passed = (uniform(0.,1.,(len(local_rows),))*count_turn[sequence%4>=2]).long()
        pose[local_rows,0] = spacing[sequence%4>=2]*(passed+.5)
        pose[local_rows,1] = uniform(-1.6,1.6,(len(local_rows),))
        subtask[local_rows]=3
        if paired:
            # Isolate the second encounter, in both mirrored layouts, with
            # varied headings rather than a prescribed successful approach.
            pose[local_rows,0]=spacing[sequence%4>=2]*1.5
            pose[local_rows,2]=uniform(-1.2,1.2,(len(local_rows),))
    frequency = uniform(.25,.8,(batch,4))
    amplitude = uniform(.3,1.2,(batch,4))
    dynamic = uniform(0.,1.,(batch,4)) < (.5 if phase in ('full','turning','turning_pair') else .15)
    amplitude *= dynamic
    amplitude[cap,3]=0.
    amplitude[turning]=0.
    angle0 = uniform(-np.pi,np.pi,(batch,4))
    motion_angle=direction[:,None]+uniform(-np.pi,np.pi,(batch,4))
    motion_axis=torch.stack((motion_angle.cos(),motion_angle.sin()),-1)
    result=dict(pose=pose, goal=goal, limits=limits, actors=actors, amplitude=amplitude,
        frequency=frequency, angle=angle0, motion_axis=motion_axis, lag=uniform(.15,.4,(batch,2)),
        gain=uniform(.8,1.15,(batch,2)), bias=uniform(-.015,.015,(batch,2)),
        track_age=uniform(.08,.24,(batch,4)), near=near, subtask=subtask)
    if calibration and 'body_response' in calibration:
        center=torch.tensor(calibration['body_response'],device=device)
        result['body_response']=center[None]*uniform(.95,1.05,(batch,*center.shape))
    elif calibration:
        for key,lo,hi in (('lag',.8,1.2),('gain',.9,1.1)):
            center=torch.tensor(calibration[key],device=device)
            result[key]=center*uniform(lo,hi,(batch,2))
        result['bias']=torch.tensor(calibration['bias'],device=device)+uniform(-1.,1.,(batch,2))*torch.tensor(calibration['residual_std'],device=device)
    return result


def body_response_features(velocity,lateral,command,feature_count=8):
    """Legacy response basis, optionally with one even low-speed term."""
    curved=torch.tanh(command[:,:1]/.1)
    features=torch.cat((velocity,lateral[:,None],command,curved,
        (command[:,0]*command[:,1])[:,None],torch.ones_like(lateral[:,None])),-1)
    return torch.cat((features,curved.square()),-1) if feature_count==9 else features


def moving_objects(world, t):
    actors=world['actors'].clone()
    if 'motion_times' in world:
        times=world['motion_times'];offsets=world['motion_offsets']
        stamp=(torch.as_tensor(t,device=actors.device)+world['time_offset'][:,None]).clamp_min(0.)
        stamp=stamp.expand_as(world['motion_duration'])
        duration=world['motion_duration']
        stamp=torch.where(world['motion_repeat'],stamp.remainder(duration),torch.minimum(stamp,duration))
        index=((stamp[...,None]>=times).sum(-1)-1).clamp(0,times.shape[-1]-2)
        begin=times.gather(-1,index[...,None]).squeeze(-1)
        end=times.gather(-1,(index+1)[...,None]).squeeze(-1)
        first=offsets.gather(-2,index[...,None,None].expand(-1,-1,1,2)).squeeze(-2)
        last=offsets.gather(-2,(index+1)[...,None,None].expand(-1,-1,1,2)).squeeze(-2)
        velocity=(last-first)/(end-begin)[...,None]
        actors[:,:,:2]+=first+(stamp-begin)[...,None]*velocity
        actors[:,:,2:4]=velocity
        return actors
    angle=world['angle']+world['frequency']*t
    actors[:,:,:2]=world['actors'][:,:,:2]+(world['amplitude']*angle.sin())[:,:,None]*world['motion_axis']
    actors[:,:,2:4]=(world['amplitude']*world['frequency']*angle.cos())[:,:,None]*world['motion_axis']
    return actors


def clearance(pose, actors, limits):
    delta=actors[...,:2]-pose[:,None,:2]
    c,s=pose[:,2].cos()[:,None],pose[:,2].sin()[:,None]
    local=torch.stack((delta[...,0]*c+delta[...,1]*s,-delta[...,0]*s+delta[...,1]*c),-1)
    # Same robot footprint as physical evaluation. For rectangular detections,
    # separating-axis clearance avoids the fictitious area of a bounding circle.
    from common.go2.geometry import FOOTPRINT
    half=torch.as_tensor(FOOTPRINT,device=pose.device,dtype=pose.dtype)
    if actors.shape[-1]>=11:
        angle=actors[...,10]-pose[:,None,2]
        ca,sa=angle.cos().abs(),angle.sin().abs();size=actors[...,8:10]
        extent_object=torch.stack((size[...,0]*ca+size[...,1]*sa,size[...,0]*sa+size[...,1]*ca),-1)
        robot_axis=local.abs()-half-extent_object
        co,so=actors[...,10].cos(),actors[...,10].sin()
        object_local=torch.stack((delta[...,0]*co+delta[...,1]*so,-delta[...,0]*so+delta[...,1]*co),-1)
        extent_robot=torch.stack((half[0]*ca+half[1]*sa,half[0]*sa+half[1]*ca),-1)
        object_axis=object_local.abs()-size-extent_robot
        object_gap=torch.cat((robot_axis,object_axis),-1).max(-1).values
    else:
        gap=(local.abs()-half).clamp_min(0.)
        object_gap=torch.sqrt(gap.square().sum(-1)+1e-8)-actors[...,4]
    object_gap=torch.where(actors[...,7]>0,object_gap,torch.full_like(object_gap,10.))
    extent=torch.stack((c[:,0].abs()*half[0]+s[:,0].abs()*half[1],
                        s[:,0].abs()*half[0]+c[:,0].abs()*half[1]),-1)
    boundary=torch.stack((pose[:,0]-extent[:,0]-limits[:,0],limits[:,1]-pose[:,0]-extent[:,0],
                          pose[:,1]-extent[:,1]-limits[:,2],limits[:,3]-pose[:,1]-extent[:,1]),-1)
    return torch.cat((object_gap,boundary),-1)


def proxy_failure(gaps):
    """Terminate on proxy geometry penetration, never on the 5 cm buffer.

    This planar envelope is a collision surrogate, not a MuJoCo contact label.
    Positive near-obstacle gaps still contribute continuous risk penalties.
    """
    return (gaps < 0.).any(-1)


@torch.no_grad()
def surface_visibility(pose, actors, maximum_range=5.):
    """Vectorized surface-sample visibility for the proxy's oriented rectangles.

    Uses the same corners/face projections as physical analytic detections.
    Geometry is environment-only; the network receives delayed track estimates.
    """
    center, half = actors[...,:2], actors[...,8:10]
    c, s = actors[...,10].cos(), actors[...,10].sin()
    delta = pose[:,None,:2]-center
    local = torch.stack((delta[...,0]*c+delta[...,1]*s, -delta[...,0]*s+delta[...,1]*c), -1)
    nearest = torch.maximum(-half, torch.minimum(local, half))
    faces = torch.stack((torch.stack((-half[...,0],nearest[...,1]),-1),
        torch.stack((half[...,0],nearest[...,1]),-1), torch.stack((nearest[...,0],-half[...,1]),-1),
        torch.stack((nearest[...,0],half[...,1]),-1)), -2)
    corners = half[:,:,None]*actors.new_tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
    points = torch.cat((faces,corners),-2)
    points = center[:,:,None]+torch.stack((points[...,0]*c[:,:,None]-points[...,1]*s[:,:,None],
                                         points[...,0]*s[:,:,None]+points[...,1]*c[:,:,None]),-1)
    ray = points-pose[:,None,None,:2]
    # Transform each ray into every potential occluder's box frame.
    dx, dy = ray[...,0,None], ray[...,1,None]
    ray_local = torch.stack((dx*c[:,None,None]+dy*s[:,None,None],
                            -dx*s[:,None,None]+dy*c[:,None,None]),-1)
    parallel = ray_local.abs()<1e-12
    denominator = torch.where(parallel, torch.ones_like(ray_local), ray_local)
    low = (-half[:,None,None]-local[:,None,None])/denominator
    high = (half[:,None,None]-local[:,None,None])/denominator
    entry, leave = torch.minimum(low,high), torch.maximum(low,high)
    inside = local.abs()<=half
    entry = torch.where(parallel, torch.where(inside[:,None,None], -torch.inf, torch.inf), entry)
    leave = torch.where(parallel, torch.where(inside[:,None,None], torch.inf, -torch.inf), leave)
    entry, leave = entry.amax(-1).clamp_min(0.), leave.amin(-1).clamp_max(1.)
    blocked = (leave>entry.clamp_min(.001))&(entry<.999)
    other = ~torch.eye(actors.shape[1],dtype=torch.bool,device=actors.device)
    blocked &= other[None,:,None,:]&(actors[:,None,None,:,7]>0)
    return ((ray.norm(dim=-1)<=maximum_range)&(~blocked.any(-1))).any(-1)&(actors[...,7]>0)


def safety_risk(gaps, object_count):
    """Equal clearance has equal training cost for objects and map boundaries."""
    risk = (F.softplus((.25-gaps)*10.)/10.).square()
    return risk[:,:object_count].amax(-1), risk[:,object_count:].amax(-1)


def rollout(model, world, steps, generator, noise=True, gradient_window=32):
    from common.go2.geometry import FOOTPRINT
    batch=len(world['pose']);device=world['pose'].device;dt=model.p.step_s
    pose=world['pose'];velocity=torch.zeros(batch,2,device=device)
    lateral_velocity=torch.zeros(batch,device=device)
    previous=velocity.clone();state=model.initial(batch,device)
    totals={k:torch.zeros((),device=device) for k in ('progress','collision','boundary','settle','smooth','motor_saturation','motor_effort')}
    minimum=torch.full((batch,),10.,device=device)
    object_minimum=minimum.clone();boundary_minimum=minimum.clone()
    peak_risk=torch.zeros(batch,device=device)
    memory=torch.zeros_like(world['actors']);ages=torch.zeros_like(world['actors'][...,7])
    finished=torch.zeros(batch,dtype=torch.bool,device=device)
    reported=finished.clone();failed=finished.clone()
    true_arrival=finished.clone()
    avoidance_success=finished.clone();succeeded=finished.clone()
    success_mode=world.get('success_mode','obstacle_clearance')
    initial_actor_centers=moving_objects(world,0.)[:,:,:2].clone()
    previous_xy=pose[:,:2]
    previous_sensed_xy=pose[:,:2]
    measured_world_velocity=torch.zeros(batch,2,device=device)
    terminal_speed_sq=torch.zeros(batch,device=device)
    active_transitions=torch.zeros((),device=device,dtype=torch.long)
    passed_barriers=torch.zeros(batch,2,device=device,dtype=torch.bool)
    for k in range(steps):
        if gradient_window and k and k%gradient_window==0:
            # Preserve every forward state, while bounding the derivative chain
            # through the recurrent policy and body. Terminal costs keep their
            # link to the last active segment of a finished episode.
            pose=torch.where(finished[:,None],pose,pose.detach())
            velocity=velocity.detach();lateral_velocity=lateral_velocity.detach()
            previous=previous.detach();state=tuple(value.detach() for value in state)
            previous_xy=previous_xy.detach();previous_sensed_xy=previous_sensed_xy.detach()
            measured_world_velocity=measured_world_velocity.detach()
        actors=moving_objects(world,k*dt)
        observations=actors.clone()
        # A causal constant-velocity track estimate with finite age; random errors
        # model sensing imperfections. Actual future positions are not features.
        age=world['track_age']
        old=moving_objects(world,k*dt-age)
        observations[:,:,:2]=old[:,:,:2]+old[:,:,2:4]*age[:,:,None]
        observations[:,:,2:4]=old[:,:,2:4]
        observations[:,:,5]=age
        observations[:,:,6]=.035
        if model.p.raw_tracks:
            visible=surface_visibility(pose,old)
            # Missing input retains the last observation and its age. No future
            # occupancy extrapolation or action restriction is imposed.
            memory=torch.where(visible[...,None],old,memory)
            ages=torch.where(visible,age,ages+dt)
            memory=memory*torch.where(ages<=1.2,1.,0.)[:,:,None]
            observations=memory.clone();observations[:,:,5]=ages
            observations[:,:,6]=.035
        if noise:
            observations[:,:,:4]=observations[:,:,:4]+torch.randn(observations[:,:,:4].shape,
                generator=generator,device=device)*torch.tensor([.025,.025,.07,.07],device=device)
        # The physical loop uses delayed XY and velocity derived from filtered
        # positions, not the instantaneous velocity of the training plant.
        delayed_xy=.4*previous_xy+.6*pose[:,:2]
        sensed=torch.cat((delayed_xy,pose[:,2:3]),-1)
        if noise:sensed=sensed+torch.randn(pose.shape,device=device,generator=generator)*torch.tensor([.002,.002,.012],device=device)
        measured_world_velocity=measured_world_velocity+(1.-np.exp(-dt/.12))*((sensed[:,:2]-previous_sensed_xy)/dt-measured_world_velocity)
        measured=torch.stack((measured_world_velocity[:,0]*sensed[:,2].cos()+measured_world_velocity[:,1]*sensed[:,2].sin(),velocity[:,1]),-1)
        if noise:measured=measured+torch.randn(velocity.shape,device=device,generator=generator)*.02
        observed_arrival=goal_reached(sensed.detach(),world['goal'])
        previous_xy=pose[:,:2];previous_sensed_xy=sensed[:,:2]
        ego,obj=encode_observation(sensed,measured,world['goal'],world['limits'],observations,
            previous,torch.full((batch,),.03,device=device),model.p.multiscale_goal,model.p.circuit_version>=2,model.p.circuit_version)
        command,state,neural=model.step(ego,obj,state)
        if 'body_response' in world:
            features=body_response_features(velocity,lateral_velocity,command,world['body_response'].shape[-1])
            response=(world['body_response']*features[:,None]).sum(-1)
            velocity=response[:,:2];lateral_velocity=response[:,2]
        else:
            velocity=velocity+(1.-torch.exp(-dt/world['lag']))*(command*world['gain']+world['bias']-velocity)
        heading=pose[:,2]+velocity[:,1]*dt
        xy=pose[:,:2]+dt*torch.stack((velocity[:,0]*heading.cos()-lateral_velocity*heading.sin(),
                                      velocity[:,0]*heading.sin()+lateral_velocity*heading.cos()),-1)
        next_pose=torch.cat((xy,heading[:,None]),-1)
        pose=torch.where(finished[:,None],pose,next_pose)
        xy=pose[:,:2]
        distance=torch.sqrt((xy-world['goal'][:,:2]).square().sum(-1)+1e-6)
        current_actors=moving_objects(world,(k+1)*dt)
        gaps=clearance(pose,current_actors,world['limits'])
        active=(~finished).float()
        active_transitions+=(~finished).sum()
        minimum=torch.minimum(minimum,torch.where(finished,minimum,gaps.min(-1).values.detach()))
        object_minimum=torch.minimum(object_minimum,torch.where(finished,object_minimum,gaps[:,:world['actors'].shape[1]].amin(-1).detach()))
        boundary_minimum=torch.minimum(boundary_minimum,torch.where(finished,boundary_minimum,gaps[:,world['actors'].shape[1]:].amin(-1).detach()))
        # Failed episodes retain their remaining-distance cost through the
        # horizon; an early collision must not buy a shorter objective window.
        totals['progress']+=(distance*((~finished)|failed).float()).mean()
        risk,boundary_risk=safety_risk(gaps,world['actors'].shape[1])
        risk=risk*active;boundary_risk=boundary_risk*active
        totals['collision']+=risk.mean()
        peak_risk=torch.maximum(peak_risk,torch.maximum(risk,boundary_risk))
        totals['boundary']+=boundary_risk.mean()
        close=torch.exp(-distance.square()/.015)
        motion=velocity[:,0].square()+lateral_velocity.square()
        totals['settle']+=(close*motion*active).mean()
        totals['smooth']+=((command-previous).square().mean(-1)*active).mean()
        totals['motor_saturation']+=(F.relu(neural['motor_logits'].abs()-2.).square().mean(-1)*active).mean()
        totals['motor_effort']+=(command.square().mean(-1)*active).mean()
        unsafe=(~finished)&proxy_failure(gaps.detach())
        # Reporting only: fully clear the first/second barrier's far face.
        # The task identity and passage counters never enter the network.
        front_extent=pose[:,2].detach().cos().abs()*FOOTPRINT[0]+pose[:,2].detach().sin().abs()*FOOTPRINT[1]
        past=pose[:,0:1].detach()-front_extent[:,None]>world['actors'][:,:2,0]+world['actors'][:,:2,8]+.05
        passed_barriers|=past&(~finished[:,None])&(~unsafe[:,None])
        failed=failed|unsafe
        true_arrival=true_arrival|((~finished)&(~unsafe)&goal_reached(pose.detach(),world['goal']))
        cleared=(~finished)&(~unsafe)&obstacle_region_cleared(pose.detach(),world['pose'],world['goal'],
            current_actors[:,:,:2],current_actors[:,:,8:10],current_actors[:,:,10],
            initial_actor_centers,current_actors[:,:,7]>0)
        avoidance_success|=cleared
        succeeded|=true_arrival if success_mode=='goal_marker_overlap' else cleared
        terminal_speed_sq=torch.where(finished,terminal_speed_sq,motion)
        reported=reported|((~finished)&(~unsafe)&observed_arrival)
        # A failed proxy episode cannot pass through a wall and keep collecting
        # goal progress. This is training termination, never an online veto.
        finished=finished|succeeded|unsafe
        previous=command
    final=torch.sqrt((pose[:,:2]-world['goal'][:,:2]).square().sum(-1)+1e-6)
    parts={key:value/steps for key,value in totals.items()}
    parts['final']=final.mean()
    parts['precision']=(final/(.08+final)).mean()
    parts['peak_risk']=peak_risk.mean()
    parts['terminal_motion']=(terminal_speed_sq*torch.exp(-final.square()/.04)).mean()
    weights=LOSS_WEIGHTS if success_mode=='goal_marker_overlap' else dict(LOSS_WEIGHTS,precision=0.)
    loss=sum(weights[key]*value for key,value in parts.items())
    metrics={k:float(v.detach()) for k,v in parts.items()}
    arrived=true_arrival&(~failed)
    avoided=avoidance_success&(~failed);succeeded=succeeded&(~failed)
    metrics.update(loss=float(loss.detach()),collision_fraction=float((object_minimum<0).float().mean()),
        success_mode=success_mode,proxy_success_fraction=float(succeeded.float().mean()),
        proxy_avoidance_fraction=float(avoided.float().mean()),
        arrival_mode=ARRIVAL_MODE,arrival_radius_m=GOAL_MARKER_RADIUS_M,
        footprint_boundary_violation_fraction=float((boundary_minimum<0).float().mean()),
        clearance_margin_warning_fraction=float((minimum<.05).float().mean()),
        safety_metric_scope='Proxy envelope penetration or map crossing ends training; 5 cm buffer is a warning and soft cost, not MuJoCo contact.',
        mean_final_distance_m=float(final.detach().mean()),proxy_arrival_fraction=float(arrived.float().mean()),
        safety_failure_fraction=float(failed.float().mean()),
        false_observed_arrival_fraction=float((reported&~true_arrival).float().mean()),
        active_proxy_transitions=int(active_transitions))
    metrics['subtasks']={}
    for index,name in enumerate(world.get('subtask_names',SUBTASKS)):
        selected=world['subtask']==index
        if selected.any():
            item=dict(count=int(selected.sum()),proxy_arrival_fraction=float(arrived[selected].float().mean()),
                proxy_success_fraction=float(succeeded[selected].float().mean()),
                proxy_avoidance_fraction=float(avoided[selected].float().mean()),
                safety_failure_fraction=float(failed[selected].float().mean()),
                mean_final_distance_m=float(final[selected].detach().mean()))
            if index>=2:
                item.update(first_barrier_passed_fraction=float(passed_barriers[selected,0].float().mean()),
                            second_barrier_passed_fraction=float(passed_barriers[selected,1].float().mean()))
            metrics['subtasks'][name]=item
    return loss,metrics


def fit_response(folder):
    """Fit a 100 ms body response, including turn-induced lateral translation.

    Recorded motion is averaged over each navigation interval. The previous
    proxy omitted lateral motion and fitted an affine zero-command drift from
    just two routes; both distort the goal-arrival learning signal.
    """
    folders=folder if isinstance(folder,(list,tuple)) else [folder]
    x=[];y=[];sources=[]
    for directory in folders:
        directory=Path(directory)
        protocol=json.loads((directory/'protocol.json').read_text(encoding='utf-8'))
        if protocol.get('independent'):raise ValueError('Fixed validation cannot be used to fit the training plant')
        for row in json.loads((directory/'episodes.json').read_text(encoding='utf-8')):
            require_go2_record(row)
            if row['collision']:continue
            sources.append(row['source'])
            with np.load(row['source']) as archive:
                a={key:archive[key] for key in ('time','pose','true_twist','command','tilt')}
            delta=np.diff(a['pose'][:,:2],axis=0)/np.diff(a['time'])[:,None]
            heading=a['pose'][1:,2]
            side=-delta[:,0]*np.sin(heading)+delta[:,1]*np.cos(heading)
            state=np.column_stack((a['true_twist'][1:],side))
            for i in range(10,len(state)-1,5):
                if a['tilt'][i+1]>.15:continue
                previous=state[i-10:i-5].mean(0);target=state[i-5:i].mean(0)
                command=a['command'][i-4:i+1].mean(0)
                x.append([*previous,*command,np.tanh(command[0]/.1),command.prod(),1.])
                y.append(target)
    x=np.asarray(x);y=np.asarray(y);coefficients=np.zeros((3,8));residual=[]
    for j,indices in enumerate(([0,3,5,7],[1,4,3,7],[2,4,6,7])):
        fitted=np.linalg.lstsq(x[:,indices],y[:,j],rcond=None)[0]
        coefficients[j,indices]=fitted
        residual.append(float(np.std(y[:,j]-x[:,indices]@fitted)))
    return dict(platform='Go2',body_response=coefficients.tolist(),residual_std=residual,sources=sources,samples=len(y),step_s=.1,
        features=['forward','yaw_rate','lateral','command_forward','command_yaw','tanh_forward_0.1','command_product','constant'],
        targets=['forward','yaw_rate','lateral'],
        scope='Offline development identification; no true motion targets enter online navigation',
        randomization='Each fitted coefficient multiplied by an independent uniform factor 0.95-1.05 per episode')


def train(folder, epochs=240, batch=48, seed=71601, resume=None, phase=None, steps=None, device='cpu', calibration_folder=None,
          response_calibration=None, learning_rate=.003, upgrade_shapes=False, gradient_window=32, upgrade_attention=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(seed)
    generator=torch.Generator(device=device).manual_seed(seed+1)
    model=SplitNavigationNetwork(BioParameters(multiscale_goal=True,raw_tracks=True,circuit_version=5 if upgrade_attention else 3)).to(device)
    calibration=(fit_response(calibration_folder) if calibration_folder else
                 load_response(response_calibration))
    inherited_updates=0
    if resume:
        previous=torch.load(resume,map_location=device,weights_only=True)
        parameters=checkpoint_parameters(previous)
        weights=previous['model']
        if upgrade_shapes:
            if parameters.circuit_version!=2:raise ValueError('Shape expansion starts from the version 2 neural model')
            parameters=replace(parameters,circuit_version=3)
            weights['object_encoder.0.weight']=F.pad(weights['object_encoder.0.weight'],(0,4))
        if upgrade_attention:
            if parameters.circuit_version!=3:raise ValueError('Sensory upgrade starts from the version 3 neural model')
            parameters=replace(parameters,circuit_version=5)
        model=SplitNavigationNetwork(parameters).to(device)
        if upgrade_attention:weights={**model.state_dict(),**weights}
        model.load_state_dict(weights);inherited_updates=previous['training']['gradient_updates']
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
    protocol=dict(seed=seed,epochs=epochs,batch=batch,device=device,parameters=asdict(model.p),
        phase=phase,steps=steps,resume=str(resume) if resume else None,
        shape_expansion=upgrade_shapes,sensory_upgrade=upgrade_attention,
        source='synthetic differentiable planar body proxy with response, sensor error and moving objects',
        authority='direct speed/yaw; no public planner teacher, mask, fallback or safety shield',
        curriculum='motor/avoid/full: 80/130/200 steps, full learning rate x0.2; explicit turning/turning_pair: 320 steps at requested rate. Pair phase uses three quarters mirrored two-barrier tasks, split into full and middle starts.',
        checkpoint_selection='last scheduled update; no physical validation selection',
        biological_status='split attractor inspired; learned encoders/readout and robot losses are engineering extensions',
        calibration=calibration,success_mode='obstacle_clearance',arrival_mode=ARRIVAL_MODE,arrival_radius_m=GOAL_MARKER_RADIUS_M,
        learning_rate=learning_rate,loss_weights=dict(LOSS_WEIGHTS,precision=0.),
        gradient_window_steps=gradient_window,
        gradient_scope='Truncated backpropagation; recurrent/body forward states persist across windows. Non-finite gradients stop before optimizer mutation.',
        safety_objective='Same 0.25m soft margin and worst-gap reduction for obstacles and boundaries; peak risk includes both.',
        settle_target='XY translation speed, including fitted lateral response when available; no final heading, yaw-rate or dwell criterion',
        training_distribution=('Three quarters mirrored two-barrier passages, half with sidewalls, half from varied-heading middle starts; quarter near-goal'
                               if phase=='turning_pair' else 'Half static alternating passages with 2-4 bars, including 2-bar/2-wall corridors and free starts between barriers; quarter near-goal and quarter ordinary full layouts'
                               if phase=='turning' else '0-4 rectangular obstacles, random travel directions, mirrored/alternating offsets and motion axes; thin walls beyond some goals; quarter near-goal starts'),
        termination='safe obstacle-region clearance or proxy penetration/map crossing; empty worlds never count as avoidance success; marker entry is diagnostic. The 5 cm margin is soft, not a failure threshold.',
        training_sensing='40ms XY delay interpolated at 100ms neural steps; velocity from positions with 120ms filter; heading current with noise; range/occlusion from rectangle surface samples using aged object states and proxy pose',
        currency_cost=None)
    save_json(folder/'protocol.json',protocol)
    sources=folder/'source';sources.mkdir()
    for name in ('bio_training.py','bio_navigation.py'):
        shutil.copy2(Path(__file__).with_name(name),sources/name)
    started=time.perf_counter();history=[];transitions=0;active_transitions=0
    for epoch in range(epochs):
        current=phase or ('motor' if epoch<epochs//4 else 'avoid' if epoch<3*epochs//4 else 'full')
        horizon=steps or dict(motor=80,avoid=130,full=200,turning=320,turning_pair=320)[current]
        current_rate=learning_rate*(.2 if phase is None and current=='full' else 1.)
        for group in optimizer.param_groups:group['lr']=current_rate
        world=sample_world(batch,device,generator,current,calibration)
        optimizer.zero_grad(set_to_none=True)
        loss,metrics=rollout(model,world,horizon,generator,gradient_window=gradient_window)
        loss.backward()
        gradient_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        optimizer.step();transitions+=batch*horizon
        active_transitions+=metrics['active_proxy_transitions']
        history.append(dict(update=epoch+1,phase=current,learning_rate=current_rate,
                            gradient_norm=float(gradient_norm),**metrics))
        if (epoch+1)%10==0 or epoch==0 or epoch+1==epochs:
            elapsed=time.perf_counter()-started
            print(epoch+1,current,'loss',round(metrics['loss'],4),'distance',round(metrics['mean_final_distance_m'],3),
                  'safe_by_task',{k:round(v['proxy_success_fraction'],3) for k,v in metrics['subtasks'].items()},
                  'wall_s',round(elapsed,1),flush=True)
            save_json(folder/'learning.json',history)
            training=dict(gradient_updates=inherited_updates+epoch+1,new_gradient_updates=epoch+1,
                proxy_transitions=transitions,proxy_simulated_seconds=transitions*model.p.step_s,
                active_proxy_transitions=active_transitions,
                physical_episodes=0,wall_seconds=elapsed,currency_cost=None,seed=seed,arrival_mode=ARRIVAL_MODE)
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
    parser.add_argument('--phase',choices=('motor','avoid','full','turning','turning_pair'))
    parser.add_argument('--steps',type=int)
    parser.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    parser.add_argument('--learning-rate',type=float,default=.003)
    parser.add_argument('--gradient-window',type=int,default=32,help='Backpropagation window in neural steps; forward state is retained.')
    parser.add_argument('--upgrade-shapes',action='store_true',help='Expand a version 2 checkpoint with initially zero shape-input weights.')
    parser.add_argument('--upgrade-attention',action='store_true',help='Use version 5 bounded learned attention and a corner-set encoder; inherits version 3 weights when resuming.')
    calibration=parser.add_mutually_exclusive_group()
    calibration.add_argument('--calibration-development',type=Path,nargs='+')
    calibration.add_argument('--response-calibration',type=Path,help='Fitted response JSON; defaults to the bundled development calibration.')
    args=parser.parse_args()
    train(args.output,args.epochs,args.batch,args.seed,args.resume,args.phase,args.steps,args.device,args.calibration_development,args.response_calibration,args.learning_rate,args.upgrade_shapes,args.gradient_window,args.upgrade_attention)


if __name__=='__main__':main()
