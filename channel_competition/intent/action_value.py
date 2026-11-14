"""Candidate-conditioned interaction risk and time, separate from identity memory.

This readout is an engineering hypothesis. Historical recurrent encoders are
frozen; only full closed-loop branch outcomes supervise the new heads.
"""
import numpy as np
import torch
from torch import nn
from .models import RateMemory, UNITS

ACTION_FEATURES = ('entry_x','entry_y','exit_x','exit_y','merge_x','merge_y',
    'speed','remaining_departure','exit_distance','tail_time','tail_time_extrapolated',
    'nominal_clearance','bounded_clearance','backup_clearance','backup_available',
    'public_cost_gap','heading_std','measured_speed','measured_turn','represented',
    'crossing_x','crossing_y','crossing_vx','crossing_vy','crossing_ax','crossing_ay','crossing_std','crossing_age',
    'occupying_x','occupying_y','occupying_vx','occupying_vy','occupying_ax','occupying_ay','occupying_std','occupying_age',
    'wait_crossing_vy','wait_occupying_vy','speed_wait','feasible_fraction')


def candidate_features(pose, twist, variance, tracks, step, routes, speeds, departure,
                       cost, feasible, near, nominal, backup, backup_clear, paths, times, identity, forecasts):
    """Only estimated state, candidate realizations and shared model results.

    Tail time uses forecast body support and obstacle physical radii. When the
    sampled route does not clear them, a flagged arc-length estimate is used.
    It is a feature, never permission to execute or a clearance certificate.
    """
    from common.go2w.coordination_task import FOOTPRINT
    n=len(speeds);wait=np.maximum(0.,(departure-step)*.02)
    geometry=(routes[:,1:4]-pose[:2]).reshape(n,6)/4.
    exit_distance=np.linalg.norm(np.diff(routes[:,:3],axis=1),axis=-1).sum(1)
    tail_time=wait+exit_distance/np.maximum(abs(speeds),.1)+.28
    extrapolated=np.ones(n)
    forward_support=FOOTPRINT[0]*abs(np.cos(paths[1:,:,2]))+FOOTPRINT[1]*abs(np.sin(paths[1:,:,2]))
    blockers=[tr for tr in forecasts if tr['centers'][0,0]+tr['physical_radius']>pose[0]-FOOTPRINT[0]]
    if blockers:
        clear=np.ones(paths[1:].shape[:2],dtype=bool)
        for track in blockers:
            clear &= paths[1:,:,0]-forward_support>track['centers'][:,0,None]+track['physical_radius']
        for i in range(n):
            reached=np.flatnonzero(clear[:,i])
            if len(reached):tail_time[i]=times[reached[0]];extrapolated[i]=0.
    baseline=cost[feasible].min() if feasible.any() else np.nanmin(cost)
    gap=np.nan_to_num((cost-baseline)/10.,nan=5.,posinf=5.,neginf=-5.)
    common=np.c_[speeds/.6,wait/1.6,exit_distance/4.,np.minimum(tail_time,60.)/30.,extrapolated,
        np.clip(nominal,-3,3),np.clip(near,-3,3),np.clip(backup_clear,-3,3),backup,gap,
        np.full(n,np.sqrt(variance)),np.full(n,twist[0]),np.full(n,twist[1]),identity>=0]
    objects=[]
    for name in ('crossing','occupying'):
        track=tracks.tracks.get(name)
        if track is None:objects.extend([0.,0.,0.,0.,0.,0.,2.,2.]);continue
        objects.extend([*(track['x'][:2]-pose[:2])/4.,*track['x'][2:],
            np.sqrt(np.linalg.eigvalsh(track['p'][:2,:2])[-1]),max(0.,(step-track['step'])*.02)])
    objects=np.tile(objects,(n,1))
    interactions=np.c_[wait*objects[:,3],wait*objects[:,11],speeds*wait,np.full(n,feasible.mean())]
    return np.c_[geometry,common,objects,interactions].astype(np.float32)


class ActionValue(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.core=RateMemory(kind) if kind in ('single','split') else None
        if self.core is not None:
            for parameter in self.core.parameters():parameter.requires_grad_(False)
        width=len(ACTION_FEATURES)+2
        self.register_buffer('mean',torch.zeros(width));self.register_buffer('scale',torch.ones(width))
        self.head=nn.Sequential(nn.Linear(width,24),nn.Tanh(),nn.Linear(24,2))

    def initial(self,batch,device=None):
        return self.core.initial(batch,device) if self.core is not None else torch.zeros(batch,2,UNITS,device=device)

    def step(self,features,state,distance,dt=.1,valid=None):
        if self.core is not None:return self.core.step(features,state,distance,dt,valid)
        evidence=torch.stack([features[...,0]*features[...,1],features[...,1]*(1-features[...,3])],1)
        if self.kind=='evidence':
            rates=torch.tensor([1.2,.3],device=features.device)[None,:,None]
            state=state+(1-torch.exp(-dt/rates))*(evidence-state)
        else:state=evidence
        return state[:,0],state,dict(H=state[:,0],P=state[:,1])

    def read(self,features):
        output=self.head((features-self.mean)/self.scale)
        probability=torch.sigmoid(output[...,0])
        seconds=1.+10.*torch.nn.functional.softplus(output[...,1])
        return probability,seconds

    def budget(self):
        return dict(kind=self.kind,action_inputs=len(ACTION_FEATURES),history_inputs=2,
            learned_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
            frozen_parameters=sum(p.numel() for p in self.parameters() if not p.requires_grad),
            history_scalars=75 if self.core is not None else 24)


def with_history(features,identity,internal):
    history=np.zeros((len(identity),2),np.float32);known=identity>=0
    history[known,0]=np.asarray(internal['H'])[0,identity[known]]
    history[known,1]=np.asarray(internal['P'])[0,identity[known]]
    return np.c_[features,history].astype(np.float32)


def rank_actions(cost,feasible,default,probability,seconds,budget,retain_default):
    if retain_default or not feasible.any():return default
    # Bounded mixed-cost residual, not seconds and not a bound on physical loss.
    value=probability/(1.+seconds/10.)
    objective=cost-budget*value
    objective[default]-=max(0.,cost[default]-cost[feasible].min())
    objective[~feasible]=np.inf
    selected=int(np.argmin(objective))
    return default if objective[default]<=objective[selected]+1e-9 else selected
