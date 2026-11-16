"""Structured fly-inspired navigation: goal comparison, slowing and steering.

PFL population comparison, LPLC1 motion-dependent slowing and distinct transient /
sustained descending responses motivate separate computations. Their convergence,
synaptic signs, release gate and robot time constants are engineering hypotheses,
not a reconstructed fly circuit. No route, action veto or external controller.
"""
from dataclasses import asdict
import math
import torch
from torch import nn
from torch.nn import functional as F
from channel_competition.bio_navigation import BioParameters
from channel_competition.spatial_navigation import directional_field


def positive_parameter(value, *shape):
    """Trainable synaptic magnitude; signs are specified by the circuit motif."""
    return nn.Parameter(torch.full(shape or (), math.log(math.expm1(value))))


class GoalComparator(nn.Module):
    """PFL-like shifted heading / goal summation, nonlinearity, population sums."""
    def __init__(self, angles):
        super().__init__()
        shifts=angles.new_tensor([3.*math.pi/8.,-3.*math.pi/8.,math.pi])
        # Express both representations in the robot frame; a common rotation
        # leaves the comparison unchanged. Positive yaw is leftward on Go2-W.
        self.register_buffer('shifted_heading',(angles[None]-shifts[:,None]).cos())
        self.register_buffer('directions',torch.stack((angles.cos(),angles.sin()),-1))
        self.raw_heading=positive_parameter(1.)
        self.raw_goal=positive_parameter(1.)
        self.raw_distance=positive_parameter(.4)
        self.raw_pfl3=positive_parameter(3.)
        self.raw_pfl2=positive_parameter(2.)
        self.readout_bias=nn.Parameter(torch.tensor(-4.))

    def forward(self, ego):
        goal=.1*torch.sinh(3.*ego[:,:2])
        distance=goal.norm(dim=-1,keepdim=True)
        amplitude=distance/(distance+F.softplus(self.raw_distance))
        goal_columns=(goal/(distance+1e-6))@self.directions.T*amplitude
        heading=F.softplus(self.raw_heading)*self.shifted_heading
        columns=F.elu(heading[None]+F.softplus(self.raw_goal)*goal_columns[:,None])+1.
        population=columns.mean(-1)
        # PFL2 input increases the slope of the bilateral nonlinear readout.
        bilateral=F.softplus(F.softplus(self.raw_pfl3)*population[:,:2]+
                             F.softplus(self.raw_pfl2)*population[:,2,None]+self.readout_bias)
        steering=bilateral-bilateral.flip(1)
        # Subtract the same model's aligned-goal response, not an angle threshold.
        aligned=(-F.softplus(self.raw_heading)+F.softplus(self.raw_goal)*amplitude)*self.directions[:,0]
        pfl2=(population[:,2]-(F.elu(aligned)+1.).mean(-1)).clamp_min(0.)
        return steering,amplitude[:,0],pfl2,columns


class MotionEvidence(nn.Module):
    """Retinotopic motion-sensitive slowing plus a separate surface pathway.

LPLC1 motivates frontolateral, size-tuned back-to-front motion sensitivity.
Static surfaces and radial closing use a robot-specific parallel population;
they are not relabelled LPLC1 or a validated LPLC2 implementation.
"""
    def __init__(self, angles):
        super().__init__()
        self.register_buffer('angles',angles)
        self.raw_range=positive_parameter(1.2)
        self.raw_size=positive_parameter(.3)
        self.raw_size_width=positive_parameter(.35)
        self.raw_motion=positive_parameter(1.5)
        self.raw_closing=positive_parameter(2.)
        self.raw_receding=positive_parameter(1.)
        self.surface_bias=nn.Parameter(torch.tensor(1.))
        self.raw_confidence=positive_parameter(.3,2)
        self.raw_front=positive_parameter(2.)
        self.raw_mix=positive_parameter(1.,2)

    def forward(self, field, ego):
        distance=field[:,0]*5.
        confidence=torch.exp(-F.softplus(self.raw_confidence[0])*field[:,2]-
                             F.softplus(self.raw_confidence[1])*field[:,3])
        # Compensate estimated body rotation; all quantities are causal inputs.
        translation_flow=field[:,6]+ego[:,5,None]*1.1
        inward=-self.angles.sin().sign()*translation_flow
        size=torch.exp(-.5*((field[:,7]-F.softplus(self.raw_size))/F.softplus(self.raw_size_width)).square())
        position=self.angles.sin().abs()*torch.sigmoid(F.softplus(self.raw_front)*self.angles.cos())
        motion=field[:,5]*confidence*size*position*torch.tanh(F.softplus(self.raw_motion)*inward).relu()
        radial=field[:,1]*1.2
        closing=(-radial).relu()/(distance+.4)
        receding=radial.relu()/(distance+.4)
        surface=field[:,4]*confidence*torch.exp(-distance/F.softplus(self.raw_range))*torch.sigmoid(
            self.surface_bias+F.softplus(self.raw_closing)*closing-F.softplus(self.raw_receding)*receding)
        evidence=1.-torch.exp(-F.softplus(self.raw_mix[0])*surface-F.softplus(self.raw_mix[1])*motion)
        return evidence,dict(motion_columns=motion,surface_columns=surface,collision_evidence=evidence,
                             translation_flow=translation_flow*field[:,4])


class FlyNavigationNetwork(nn.Module):
    """Learnable circuit with explicit speed inhibition and bilateral action states."""
    architecture='fly_circuit_v1'

    def __init__(self, parameters=None):
        super().__init__()
        self.p=parameters or BioParameters(object_slots=8,circuit_version=3)
        angles=(torch.arange(64)+.5)*(2*math.pi/64)-math.pi
        self.register_buffer('directions',torch.stack((angles.cos(),angles.sin()),-1))
        self.register_buffer('ipsilateral',(angles.sin()>0).float())
        self.goal=GoalComparator(angles)
        self.evidence=MotionEvidence(angles)
        n=self.p.units
        # Left action cells receive opposite-side excitation and same-side
        # inhibition. The right population uses exactly reflected connections.
        self.raw_spatial=nn.Parameter(2.*angles.cos().expand(n,-1).clone()+.05*torch.randn(n,64))
        self.raw_avoid=positive_parameter(3.,2,n)
        self.raw_goal_drive=positive_parameter(2.,2,n)
        self.raw_goal_shunt=positive_parameter(2.)
        self.raw_brake_pool=nn.Parameter(2.*angles.cos())
        self.body_feedback=nn.Linear(2,n,bias=False)
        with torch.no_grad():
            self.body_feedback.weight[:,0]=-.1
            self.body_feedback.weight[:,1]=.1
        self.release=nn.Linear(4*n+2,n)
        nn.init.zeros_(self.release.weight);nn.init.constant_(self.release.bias,-1.5)
        with torch.no_grad():
            ids=torch.arange(n)
            self.release.weight[ids,ids]=-1.
            self.release.weight[ids,n+ids]=1.
        self.raw_self=positive_parameter(.4,n)
        self.raw_opponent=positive_parameter(.4,n)
        self.raw_tau=nn.Parameter(torch.zeros(3))
        self.raw_turn=positive_parameter(1.,2,n)
        self.raw_advance=positive_parameter(.8)
        self.raw_brake=positive_parameter(3.)
        self.raw_pfl2_brake=positive_parameter(.5)
        self.raw_turn_brake=positive_parameter(.2)
        self.raw_velocity_feedback=positive_parameter(.1)
        self.critic=nn.Sequential(nn.Linear(3*n+2,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.critic[-1].weight);nn.init.zeros_(self.critic[-1].bias)
        self.log_std=nn.Parameter(torch.tensor([-.8,-.4]))

    def initial(self,batch,device=None):
        # Fast activity, adaptation trace, sustained activity. No chosen route.
        return tuple(torch.zeros(batch,2,self.p.units,device=device) for _ in range(3))

    def features(self,ego,objects):
        field=directional_field(ego,objects,self.directions,include_motion=True)
        evidence,neural=self.evidence(field,ego)
        goal,advance,pfl2,goal_columns=self.goal(ego)
        bilateral=torch.stack((evidence,evidence.flip(-1)),1)
        weights=F.softplus(self.raw_spatial)*self.ipsilateral
        weights=weights/weights.sum(-1,keepdim=True)
        same=torch.einsum('bsd,nd->bsn',bilateral,weights)
        avoidance=same.flip(1)-same
        # Symmetric pooling, learned as part of the neural braking pathway.
        pool=F.softplus(self.raw_brake_pool+self.raw_brake_pool.flip(0))
        urgency=(evidence*pool).sum(-1)/pool.sum()
        goal=goal/(1.+F.softplus(self.raw_goal_shunt)*urgency[:,None])
        body=ego[:,[5,7]]
        body=torch.stack((body[:,0],body[:,1]-body[:,0]),-1)
        body=torch.stack((body,-body),1)
        feedback=self.body_feedback(body)
        drives=[F.softplus(self.raw_goal_drive[i])*goal[:,:,None]+
                F.softplus(self.raw_avoid[i])*avoidance+feedback for i in range(2)]
        common=torch.stack((urgency,advance,pfl2,ego[:,4]),-1)[:,None].expand(-1,2,-1)
        features=torch.cat((*drives,common,body),-1)
        neural.update(directional_field=field,pfl_columns=goal_columns,pfl2_gain=pfl2,
                      goal_drive=goal,avoidance_drive=avoidance,braking_drive=urgency)
        return features,neural

    def dynamics(self,features,state,dt=None,with_value=True):
        n=self.p.units
        fast_drive,slow_drive,common,body=torch.split(features,[n,n,4,2],-1)
        fast,adaptation,sustained=state
        dt=self.p.step_s if dt is None else dt
        fast_tau=.08+.12*self.raw_tau[0].sigmoid()
        adaptation_tau=.25+.4*self.raw_tau[1].sigmoid()
        slow_tau=.45+1.05*self.raw_tau[2].sigmoid()
        fast=fast+(1.-torch.exp(-dt/fast_tau))*(fast_drive.tanh().relu()-fast)
        adaptation=adaptation+(1.-torch.exp(-dt/adaptation_tau))*(fast-adaptation)
        transient=fast-adaptation
        release=torch.sigmoid(self.release(torch.cat((fast_drive,fast_drive.flip(1),sustained,sustained.flip(1),body),-1)))
        target=(slow_drive+F.softplus(self.raw_self)*sustained-
                F.softplus(self.raw_opponent)*sustained.flip(1)).tanh().relu()
        effective_tau=slow_tau*(1.-release)+fast_tau*release
        sustained=sustained+(1.-torch.exp(-dt/effective_tau))*(target-sustained)
        bilateral=(F.softplus(self.raw_turn[0])*transient+F.softplus(self.raw_turn[1])*sustained).mean(-1)
        turn=bilateral[:,0]-bilateral[:,1]
        urgency,advance,pfl2,velocity=common.mean(1).unbind(-1)
        speed=(F.softplus(self.raw_advance)*advance-F.softplus(self.raw_brake)*urgency-
               F.softplus(self.raw_pfl2_brake)*pfl2-F.softplus(self.raw_turn_brake)*turn.abs()-
               F.softplus(self.raw_velocity_feedback)*velocity)
        mean=torch.stack((speed,turn),-1)
        activity=torch.cat((fast.mean(1),adaptation.mean(1),sustained.mean(1),
                            urgency[:,None],advance[:,None]),-1)
        value=self.critic(activity.detach()).squeeze(-1) if with_value else None
        neural=dict(fast=fast,adaptation=adaptation,transient=transient,sustained=sustained,
                    release_gate=release,motor_logits=mean)
        return mean,value,(fast,adaptation,sustained),neural

    def decode(self,latent):
        motor=latent.tanh()
        speed=torch.where(motor[:,0]>=0,motor[:,0]*self.p.forward_limit_mps,
                          motor[:,0]*self.p.reverse_limit_mps)
        return torch.stack((speed,motor[:,1]*self.p.turn_limit_rps),-1)

    def policy(self,ego,objects,state,dt=None,with_value=True):
        features,neural=self.features(ego,objects)
        mean,value,state,dynamics=self.dynamics(features,state,dt,with_value)
        neural.update(dynamics)
        return mean,value,state,neural

    def step(self,ego,objects,state,dt=None,intervention=None):
        if intervention is not None:
            raise ValueError('H/P interventions do not apply to the fly circuit')
        mean,_,state,neural=self.policy(ego,objects,state,dt,with_value=False)
        return self.decode(mean),state,neural

    def budget(self):
        return dict(architecture=self.architecture,parameters=asdict(self.p),
            trainable_parameters=sum(v.numel() for v in self.parameters()),
            deployment_parameters=sum(v.numel() for name,v in self.named_parameters()
                                      if not name.startswith('critic.') and name!='log_std'),
            dynamic_scalars=6*self.p.units,directional_columns=64,
            authority='Direct neural forward/reverse/yaw; no planner, action veto or terminal takeover',
            biology='PFL shifted comparison, LPLC1 motion-sensitive slowing, transient/sustained steering; convergence and release are robot hypotheses',
            perception='Causal tracked surfaces with geometric motion proxies, not measured visual flow or a real LiDAR frontend')
