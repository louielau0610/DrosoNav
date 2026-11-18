"""Ordinary GRU control with the same causal directional/motion representation."""
from dataclasses import asdict
import math
import torch
from torch import nn
from torch.nn import functional as F
from channel_competition.bio_navigation import BioParameters
from channel_competition.spatial_navigation import directional_field
from channel_competition.fly_navigation import (MotionAnticipation,FlyNavigationNetwork,
    body_directional_field,frontal_motion_context,positive_parameter)


class DirectionalGRUNetwork(nn.Module):
    architecture='directional_gru_v1'
    recurrent_state_names=('gru_hidden',)

    def __init__(self,parameters=None):
        super().__init__()
        self.p=parameters or BioParameters(object_slots=8,circuit_version=3)
        angle=(torch.arange(64)+.5)*(2*math.pi/64)-math.pi
        self.register_buffer('directions',torch.stack((angle.cos(),angle.sin()),-1))
        self.anticipation=MotionAnticipation()
        n=self.p.units
        # The shared representation includes all 8 directional fields, local
        # motion occupancy, signed XY motion columns and fore/aft approach.
        self.sensory=nn.Sequential(nn.Linear(13+8*64+64+128+2,n),nn.Tanh())
        self.memory=nn.GRUCell(n,n)
        self.motor=nn.Linear(n,2)
        nn.init.normal_(self.motor.weight,std=.01)
        nn.init.zeros_(self.motor.bias)
        with torch.no_grad():self.motor.bias[0]=.25
        self.critic=nn.Sequential(nn.Linear(2*n,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.critic[-1].weight);nn.init.zeros_(self.critic[-1].bias)
        self.log_std=nn.Parameter(torch.tensor([-1.8,-2.3]))

    def initial(self,batch,device=None):
        return (torch.zeros(batch,self.p.units,device=device),)

    def features(self,ego,objects):
        field=directional_field(ego,objects,self.directions,include_motion=True)
        local,brake,neural=self.anticipation(ego,objects,self.directions,self.p.raw_tracks)
        encoded=torch.cat((ego,field.flatten(1),F.softplus(self.anticipation.raw_local_gain)*local,
            neural['anticipated_velocity_columns'].flatten(1),F.softplus(self.anticipation.raw_brake_gain)*brake),-1)
        neural['directional_field']=field
        return self.sensory(encoded),neural

    def dynamics(self,features,state,dt=None,with_value=True):
        hidden=self.memory(features,state[0])
        mean=self.motor(hidden)
        value=self.critic(torch.cat((state[0],features),-1).detach()).squeeze(-1) if with_value else None
        return mean,value,(hidden,),dict(gru_hidden=hidden,motor_logits=mean)

    def policy(self,ego,objects,state,dt=None,with_value=True):
        features,neural=self.features(ego,objects)
        mean,value,state,activity=self.dynamics(features,state,dt,with_value)
        neural.update(activity)
        return mean,value,state,neural

    def decode(self,latent):
        return FlyNavigationNetwork.decode(self,latent)

    def step(self,ego,objects,state,dt=None,intervention=None):
        if intervention is not None:
            raise ValueError('H/P interventions do not apply to the GRU')
        mean,_,state,neural=self.policy(ego,objects,state,dt,with_value=False)
        return self.decode(mean),state,neural

    def budget(self):
        return dict(architecture=self.architecture,parameters=asdict(self.p),
            trainable_parameters=sum(p.numel() for p in self.parameters()),
            deployment_parameters=sum(p.numel() for name,p in self.named_parameters()
                                      if not name.startswith('critic.') and name!='log_std'),
            dynamic_scalars=self.p.units,directional_columns=64,
            authority='Direct GRU forward/reverse/yaw; no planner, action veto or terminal takeover',
            learning='Same PPO interface; Gaussian motor exploration, deterministic mean deployment',
            perception='Same directional_field and MotionAnticipation as fly_circuit_v9, including signed motion; no schedules or truth')


class BodyAwareGRUNetwork(DirectionalGRUNetwork):
    """Ordinary GRU with the v17 sensory information, without circuit recurrence."""
    architecture='directional_gru_v2'

    def __init__(self,parameters=None):
        super().__init__(parameters)
        self.sensory=nn.Sequential(nn.Linear(13+8*64+64+128+2+2*64,self.p.units),nn.Tanh())
        self.raw_body_extent=positive_parameter(.35,2)
        self.raw_motion_normalization=positive_parameter(1.)
        self.raw_motion_near_width=positive_parameter(.25)
        self.raw_body_motion_mix=nn.Parameter(torch.logit(torch.tensor(.25)))

    def features(self,ego,objects):
        extent=F.softplus(self.raw_body_extent)
        field=directional_field(ego,objects,self.directions,include_motion=True)
        body=body_directional_field(ego,objects,self.directions,extent,boundaries=True)
        context=frontal_motion_context(ego,objects,self.p.raw_tracks,extent,F.softplus(self.raw_motion_near_width))
        local,brake,neural=self.anticipation(ego,objects,self.directions,self.p.raw_tracks,
            signed_context=context,body_extent=extent,body_mix=self.raw_body_motion_mix.sigmoid())
        gain=1./(1.+F.softplus(self.raw_motion_normalization)*neural['anticipated_activity'])
        velocity=neural['anticipated_velocity_columns']*gain[:,None]
        encoded=torch.cat((ego,field.flatten(1),F.softplus(self.anticipation.raw_local_gain)*local,
            velocity.flatten(1),F.softplus(self.anticipation.raw_brake_gain)*brake,body[:,[0,4]].flatten(1)),-1)
        neural.update(directional_field=field,local_body_field=body,motion_context=context,
                      normalized_velocity_columns=velocity,motion_population_gain=gain)
        return self.sensory(encoded),neural

    def budget(self):
        result=super().budget()
        result['perception']='Shared raw and body/map directional fields, frontal context, population-normalized signed motion and turning-body approach as fly_circuit_v17; independently learnable shared frontend'
        return result
