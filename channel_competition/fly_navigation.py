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
        # leaves the comparison unchanged. Positive yaw is leftward on Go2.
        self.register_buffer('shifted_heading',(angles[None]-shifts[:,None]).cos())
        self.register_buffer('directions',torch.stack((angles.cos(),angles.sin()),-1))
        self.raw_heading=positive_parameter(1.)
        self.raw_goal=positive_parameter(1.)
        self.raw_goal_uncertainty=positive_parameter(.5)
        self.raw_distance=positive_parameter(.4)
        self.raw_pfl3=positive_parameter(3.)
        self.raw_pfl2=positive_parameter(2.)
        self.readout_bias=nn.Parameter(torch.tensor(-4.))

    def confidence(self, ego):
        """Learnable attenuation of uncertain goal bearings, a robot prior."""
        return torch.exp(-F.softplus(self.raw_goal_uncertainty)*ego[:,8].square())

    def forward(self, ego):
        goal=.1*torch.sinh(3.*ego[:,:2])
        distance=goal.norm(dim=-1,keepdim=True)
        amplitude=distance/(distance+F.softplus(self.raw_distance))
        directional_amplitude=amplitude*self.confidence(ego)[:,None]
        goal_columns=(goal/(distance+1e-6))@self.directions.T*directional_amplitude
        heading=F.softplus(self.raw_heading)*self.shifted_heading
        columns=F.elu(heading[None]+F.softplus(self.raw_goal)*goal_columns[:,None])+1.
        population=columns.mean(-1)
        # PFL2 input increases the slope of the bilateral nonlinear readout.
        bilateral=F.softplus(F.softplus(self.raw_pfl3)*population[:,:2]+
                             F.softplus(self.raw_pfl2)*population[:,2,None]+self.readout_bias)
        steering=bilateral-bilateral.flip(1)
        # Subtract the same model's aligned-goal response, not an angle threshold.
        aligned=(-F.softplus(self.raw_heading)+F.softplus(self.raw_goal)*directional_amplitude)*self.directions[:,0]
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
        self.raw_surface_uncertainty=positive_parameter(.3,2)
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
        # Age weakens measured motion evidence, but must not erase a tracked
        # stationary surface. Positive uncertainty gains are a robot prior.
        uncertainty=F.softplus(self.raw_surface_uncertainty[0])*field[:,2]+F.softplus(self.raw_surface_uncertainty[1])*field[:,3]
        surface=field[:,4]*torch.exp(-distance/F.softplus(self.raw_range))*torch.sigmoid(
            self.surface_bias+F.softplus(self.raw_closing)*closing-F.softplus(self.raw_receding)*receding+uncertainty)
        evidence=1.-torch.exp(-F.softplus(self.raw_mix[0])*surface-F.softplus(self.raw_mix[1])*motion)
        return evidence,dict(motion_columns=motion,surface_columns=surface,collision_evidence=evidence,
                             translation_flow=translation_flow*field[:,4])


class FlyNavigationNetwork(nn.Module):
    """Learnable circuit with explicit speed inhibition and bilateral action states."""
    architecture='fly_circuit_v2'

    def __init__(self, parameters=None):
        super().__init__()
        self.p=parameters or BioParameters(object_slots=8,circuit_version=3)
        angles=(torch.arange(64)+.5)*(2*math.pi/64)-math.pi
        self.register_buffer('directions',torch.stack((angles.cos(),angles.sin()),-1))
        self.goal=GoalComparator(angles)
        self.evidence=MotionEvidence(angles)
        n=self.p.units
        # Left action cells receive opposite-side excitation and same-side
        # inhibition. The right population uses exactly reflected connections.
        self.raw_spatial=nn.Parameter(2.*angles[32:].cos().expand(n,-1).clone()+.05*torch.randn(n,32))
        self.raw_avoid_excitation=positive_parameter(3.,2,n)
        self.raw_avoid_inhibition=positive_parameter(3.,2,n)
        self.raw_goal_drive=positive_parameter(2.,2,n)
        self.raw_goal_shunt=positive_parameter(2.)
        # Fore/aft populations retain different motion directions; each shares
        # left/right weights without redundant or permanently masked parameters.
        self.raw_brake_pool=nn.Parameter(torch.stack((2.*angles[32:].cos(),-2.*angles[32:].cos())))
        self.body_feedback=nn.Linear(2,n,bias=False)
        with torch.no_grad():
            self.body_feedback.weight[:,0]=-.1
            self.body_feedback.weight[:,1]=.1
        self.release=nn.Linear(6*n+2,n)
        nn.init.zeros_(self.release.weight);nn.init.constant_(self.release.bias,-1.5)
        with torch.no_grad():
            ids=torch.arange(n)
            self.release.weight[ids,ids]=-1.
            self.release.weight[ids,n+ids]=1.
        self.raw_self=positive_parameter(.4,n)
        self.raw_opponent=positive_parameter(.4,n)
        # A learnable asymmetry permits a choice under exactly balanced input.
        # Zero initialization specifies no preferred bypass side. Reflecting a
        # trained policy requires reflecting this internal bias as well.
        self.decision_bias=nn.Parameter(torch.zeros(n))
        self.raw_tau=nn.Parameter(torch.zeros(3))
        self.raw_turn=positive_parameter(1.,2,n)
        self.raw_advance=positive_parameter(.8)
        self.raw_brake=positive_parameter(3.,2)
        self.raw_pfl2_brake=positive_parameter(.5)
        self.raw_turn_brake=positive_parameter(.2)
        self.raw_velocity_feedback=positive_parameter(.1)
        self.travel_readout=nn.Linear(4*n+2,1,bias=False)
        nn.init.zeros_(self.travel_readout.weight)
        # Per-side causal features and states retain alignment information.
        # Averaging states first would erase complementary left/right activity.
        self.critic=nn.Sequential(nn.Linear(7*n+8,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.critic[-1].weight);nn.init.zeros_(self.critic[-1].bias)
        self.log_std=nn.Parameter(torch.tensor([-.8,-.4]))

    def initial(self,batch,device=None):
        # Neutral firing rate, adaptation trace and sustained rate. Smooth
        # rectification has a nonzero derivative at the balanced resting point.
        return tuple(torch.full((batch,2,self.p.units),.5,device=device) for _ in range(3))

    def features(self,ego,objects):
        field=directional_field(ego,objects,self.directions,include_motion=True)
        evidence,neural=self.evidence(field,ego)
        goal,advance,pfl2,goal_columns=self.goal(ego)
        bilateral=torch.stack((evidence,evidence.flip(-1)),1)
        weights=F.softplus(self.raw_spatial)
        weights=weights/weights.sum(-1,keepdim=True)
        same=torch.einsum('bsd,nd->bsn',bilateral[:,:,32:],weights)
        avoidance=same.flip(1)-same
        # Symmetric pooling, learned as part of the neural braking pathway.
        pool=F.softplus(torch.cat((self.raw_brake_pool.flip(-1),self.raw_brake_pool),-1))
        directional_brake=evidence@pool.T/pool.sum(-1)
        urgency=directional_brake.mean(-1)
        goal_unshunted=goal
        goal=goal/(1.+F.softplus(self.raw_goal_shunt)*urgency[:,None])
        body=ego[:,[5,7]]
        body=torch.stack((body[:,0],body[:,1]-body[:,0]),-1)
        body=torch.stack((body,-body),1)
        feedback=self.body_feedback(body)
        drives=[F.softplus(self.raw_goal_drive[i])*goal[:,:,None]+
                F.softplus(self.raw_avoid_excitation[i])*same.flip(1)-
                F.softplus(self.raw_avoid_inhibition[i])*same+feedback for i in range(2)]
        target=.1*torch.sinh(3.*ego[:,:2])
        confidence=self.goal.confidence(ego)
        alignment=target[:,0]/(target.norm(dim=-1)+1e-6)*confidence
        common=torch.cat((directional_brake,torch.stack((advance,pfl2,ego[:,4],alignment),-1)),-1)[:,None].expand(-1,2,-1)
        # Preserve absolute same/opposite-side evidence for state updates.
        features=torch.cat((*drives,same,same.flip(1),common,body),-1)
        neural.update(directional_field=field,pfl_columns=goal_columns,pfl2_gain=pfl2,
                      goal_drive=goal,goal_confidence=confidence,avoidance_drive=avoidance,side_evidence=same,
                      braking_drive=urgency,directional_brake=directional_brake,
                      goal_unshunted=goal_unshunted,
                      goal_projection=torch.stack([(F.softplus(self.raw_goal_drive[i])*goal[:,:,None]).mean(-1) for i in range(2)],1),
                      obstacle_projection=torch.stack([(F.softplus(self.raw_avoid_excitation[i])*same.flip(1)-F.softplus(self.raw_avoid_inhibition[i])*same).mean(-1) for i in range(2)],1),
                      body_projection=feedback.mean(-1))
        return features,neural

    def dynamics(self,features,state,dt=None,with_value=True):
        n=self.p.units
        fast_drive,slow_drive,same,opposite,common,body=torch.split(features,[n,n,n,n,6,2],-1)
        fast,adaptation,sustained=state
        bias=torch.stack((self.decision_bias,-self.decision_bias))[None]
        fast_drive=fast_drive+bias;slow_drive=slow_drive+bias
        dt=self.p.step_s if dt is None else dt
        fast_tau=.08+.12*self.raw_tau[0].sigmoid()
        adaptation_tau=.25+.4*self.raw_tau[1].sigmoid()
        slow_tau=.45+1.05*self.raw_tau[2].sigmoid()
        fast=fast+(1.-torch.exp(-dt/fast_tau))*(.5+.5*fast_drive.tanh()-fast)
        adaptation=adaptation+(1.-torch.exp(-dt/adaptation_tau))*(fast-adaptation)
        transient=fast-adaptation
        release=torch.sigmoid(self.release(torch.cat((fast_drive,fast_drive.flip(1),sustained-.5,sustained.flip(1)-.5,same,opposite,body),-1)))
        target=.5+.5*(slow_drive+F.softplus(self.raw_self)*(sustained-.5)-
                      F.softplus(self.raw_opponent)*(sustained.flip(1)-.5)).tanh()
        effective_tau=slow_tau*(1.-release)+fast_tau*release
        sustained=sustained+(1.-torch.exp(-dt/effective_tau))*(target-sustained)
        bilateral=(F.softplus(self.raw_turn[0])*transient+F.softplus(self.raw_turn[1])*sustained).mean(-1)
        front,back,advance,pfl2,velocity,alignment=common.mean(1).unbind(-1)
        # Continuous task drive also scales turning; a resting, zero-distance
        # goal is an equilibrium even near a surface or with residual memory.
        turn_intent=bilateral[:,0]-bilateral[:,1]
        turn=turn_intent*advance
        activity=torch.cat((fast.mean(1),adaptation.mean(1),sustained.mean(1),
                            (sustained[:,0]-sustained[:,1]).abs()),-1)
        context=torch.cat((activity[:,:3*n]-.5,activity[:,3*n:],front[:,None],back[:,None]),-1)
        intent=F.softplus(self.raw_advance)*alignment+self.travel_readout(context).squeeze(-1)
        drive=advance*intent-F.softplus(self.raw_velocity_feedback)*velocity
        inhibition=F.softplus(self.raw_brake)*torch.stack((front,back),-1)
        inhibition=inhibition+(F.softplus(self.raw_pfl2_brake)*pfl2+F.softplus(self.raw_turn_brake)*turn.abs())[:,None]
        # Inhibition reduces the corresponding motor population; it cannot
        # create an opposite-direction drive. Goal amplitude vanishes at zero
        # displacement, without a terminal region, threshold or controller.
        # This push-pull split uses the balanced derivative at zero drive.
        locomotor=.5*torch.stack((drive.abs()+drive,drive.abs()-drive),-1)*torch.exp(-inhibition)
        speed=locomotor[:,0]-locomotor[:,1]
        value_input=torch.cat((fast,adaptation,sustained,features),-1).detach()
        value=self.critic(value_input).mean(1).squeeze(-1) if with_value else None
        mean=torch.stack((speed,turn),-1)
        neural=dict(fast=fast,adaptation=adaptation,transient=transient,sustained=sustained,
                    release_gate=release,motor_logits=mean,travel_drive=drive,locomotor_populations=locomotor,
                    fast_input=fast_drive.mean(-1),slow_input=slow_drive.mean(-1),
                    motor_inhibition=inhibition,goal_alignment=alignment,goal_amplitude=advance,
                    travel_intent=intent,turn_intent=turn_intent,
                    velocity_feedback=F.softplus(self.raw_velocity_feedback)*velocity,
                    motor_base_inhibition=inhibition-(F.softplus(self.raw_turn_brake)*turn.abs())[:,None])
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


class FlyIntentNetwork(FlyNavigationNetwork):
    """Persistent, learned steering intention upstream of the fast/slow circuit.

    Training samples the next intention and then the motor action, with an
    explicit joint probability. Deployment uses both conditional means. This
    is a robot learning hypothesis, not an identified fly intention neuron.
    """
    architecture='fly_circuit_v3'

    def __init__(self,parameters=None):
        super().__init__(parameters)
        n=self.p.units
        # Current drive conflict, prior sustained decision and absolute hazards
        # can all update the intention; no obstacle side is selected by a rule.
        self.intent_target=nn.Linear(4*n+2,1)
        self.intent_timescale=nn.Linear(4*n+2,1)
        nn.init.zeros_(self.intent_target.weight);nn.init.zeros_(self.intent_target.bias)
        nn.init.zeros_(self.intent_timescale.weight)
        nn.init.constant_(self.intent_timescale.bias,math.log(1.65/.2))
        self.raw_intent_gain=positive_parameter(1.,2)
        self.intent_log_std=nn.Parameter(torch.tensor(-.4))
        # Most exploration now enters the persistent intention, while a small
        # motor residual retains direct learning of advance, reverse and stop.
        with torch.no_grad():self.log_std.copy_(torch.tensor([-1.8,-2.3]))
        # The critic precedes this step's stochastic choices. Conditioning on
        # the newly sampled intention would create an action-dependent baseline.
        self.critic=nn.Sequential(nn.Linear(7*n+9,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.critic[-1].weight);nn.init.zeros_(self.critic[-1].bias)

    def initial(self,batch,device=None):
        return (*super().initial(batch,device),torch.zeros(batch,1,device=device))

    def intention_distribution(self,features,state,dt=None):
        n=self.p.units
        fast,_,sustained,previous=state
        context=torch.cat((features[:,0,:n]-features[:,1,:n],
            sustained[:,0]-sustained[:,1],features[:,0,2*n:3*n],
            features[:,1,2*n:3*n],features[:,0,4*n:4*n+2]),-1)
        target=self.intent_target(context).tanh()
        tau=.15+1.85*self.intent_timescale(context).sigmoid()
        retention=torch.exp(-(self.p.step_s if dt is None else dt)/tau)
        mean=retention*previous+(1.-retention)*target
        scale=self.intent_log_std.exp()*(1.-retention.square()).sqrt()
        return torch.distributions.Normal(mean,scale),target,1.-retention

    def project_intent(self,features,intent):
        n=self.p.units
        bilateral=torch.stack((intent.tanh(),-intent.tanh()),1)
        gains=F.softplus(self.raw_intent_gain)
        driven=torch.cat((features[:,:,:n]+gains[0]*bilateral,
                          features[:,:,n:2*n]+gains[1]*bilateral,features[:,:,2*n:4*n+8]),-1)
        return driven,dict(intent_projection=gains[None,:,None]*bilateral.squeeze(-1)[:,None])

    def dynamics(self,features,state,dt=None,with_value=True,intent=None,sample_intent=False,generator=None,refresh=None,renewal=False):
        distribution,target,update=self.intention_distribution(features,state,dt)
        if renewal or refresh is not None:
            # A latent decision is either retained exactly or resampled. The
            # update event itself is a learned action with its own likelihood.
            renewal_distribution=torch.distributions.Bernoulli(probs=update)
            proposal=torch.distributions.Normal(target,self.intent_log_std.exp())
            if intent is None:
                refresh=torch.bernoulli(update,generator=generator)
                candidate=target+proposal.scale*torch.randn(target.shape,device=target.device,generator=generator)
                intent=torch.where(refresh.bool(),candidate,state[3])
            log_prob=(renewal_distribution.log_prob(refresh)+refresh*proposal.log_prob(intent)).sum(-1)
            entropy=(renewal_distribution.entropy()+update*proposal.entropy()).sum(-1)
        elif intent is None:
            intent=distribution.mean
            if sample_intent:
                intent=intent+distribution.scale*torch.randn(intent.shape,device=intent.device,generator=generator)
        if refresh is None:
            log_prob=distribution.log_prob(intent).sum(-1);entropy=distribution.entropy().sum(-1)
        n=self.p.units
        driven,projection=self.project_intent(features,intent)
        mean,_,updated,neural=super().dynamics(driven,state[:3],dt,with_value=False)
        value_input=torch.cat((*state[:3],features[:,:,:4*n+8],state[3][:,None].expand(-1,2,-1)),-1).detach()
        value=self.critic(value_input).mean(1).squeeze(-1) if with_value else None
        neural.update(intent=intent,intent_mean=distribution.mean,intent_target=target,
                      intent_update=update,intent_log_prob=log_prob,intent_entropy=entropy,
                      **projection)
        if refresh is not None:neural['intent_refresh']=refresh
        return mean,value,(*updated,intent),neural

    def policy(self,ego,objects,state,dt=None,with_value=True,intent=None,sample_intent=False,generator=None,refresh=None,renewal=False):
        features,neural=self.features(ego,objects)
        mean,value,state,dynamics=self.dynamics(features,state,dt,with_value,intent,sample_intent,generator,refresh,renewal)
        neural.update(dynamics)
        return mean,value,state,neural

    def budget(self):
        result=super().budget()
        result['deployment_parameters']-=1  # Intention exploration variance.
        result['dynamic_scalars']+=1
        result['learning']='Joint intention and motor PPO; learned persistent intention remains during deterministic execution'
        return result


class FlyIntentCompetitionNetwork(FlyIntentNetwork):
    """One candidate change: intention and sensed hazard shunt goal drive.

    This continuous, trainable relation does not choose a bypass side or replace
    the goal. It leaves all action decisions with the recurrent neural circuit.
    """
    architecture='fly_circuit_v4'

    def __init__(self,parameters=None):
        super().__init__(parameters)
        self.raw_intent_competition=positive_parameter(8.)

    def features(self,ego,objects):
        features,neural=super().features(ego,objects)
        goal=neural['goal_drive'][:,:,None]
        projections=[F.softplus(self.raw_goal_drive[i])*goal for i in range(2)]
        return torch.cat((features,*projections),-1),neural

    def project_intent(self,features,intent):
        n=self.p.units
        driven,neural=super().project_intent(features,intent)
        hazard=features[:,0,4*n:4*n+2].mean(-1,keepdim=True)
        retention=1./(1.+F.softplus(self.raw_intent_competition)*intent.tanh().square()*hazard)
        goal=features[:,:,4*n+8:]
        inputs=driven[:,:,:2*n]-(1.-retention[:,None])*goal
        neural.update(intent_goal_retention=retention,
            effective_goal_projection=torch.stack([g.mean(-1) for g in (goal*retention[:,None]).split(n,-1)],1))
        return torch.cat((inputs,driven[:,:,2*n:]),-1),neural


class FlyLocalGoalNetwork(FlyIntentNetwork):
    """Persistent choice modulates a learned directional goal population.

    Spatial inhibition, goal excitation and intention compete before PFL goal
    comparison. The resulting local direction drives both steering and travel.
    This is a robot neural hypothesis, not a reconstructed biological circuit.
    Deployment retains the same stochastic hold/reselect policy as collection;
    only the small upstream motor exploration is omitted.
    """
    architecture='fly_circuit_v5'
    deployment_intent_renewal=True

    def __init__(self,parameters=None):
        super().__init__(parameters)
        del self.raw_intent_gain
        self.raw_local_goal=positive_parameter(4.)
        self.raw_local_hazard=positive_parameter(14.)
        self.raw_local_range=positive_parameter(2.)
        self.raw_local_choice=positive_parameter(6.)
        self.raw_local_spread=positive_parameter(.3)
        with torch.no_grad():
            self.raw_brake.copy_(positive_parameter(6.,2))
            self.raw_turn_brake.copy_(positive_parameter(2.))
            # Hazard can revise the time scale from initialization; learning
            # still controls the target, probability and every synaptic gain.
            n=self.p.units
            self.intent_timescale.weight[:,2*n:4*n]=-4./n

    def features(self,ego,objects):
        features,neural=super().features(ego,objects)
        projections=[F.softplus(self.raw_goal_drive[i])*neural['goal_drive'][:,:,None] for i in range(2)]
        cached=torch.cat((ego,neural['directional_field'][:,0],neural['directional_field'][:,4]),-1)
        return torch.cat((features,*projections,cached[:,None].expand(-1,2,-1)),-1),neural

    def project_intent(self,features,intent):
        n=self.p.units;end=4*n+8
        original=features[:,:,:end]
        old_goal=features[:,:,end:end+2*n]
        cached=features[:,0,end+2*n:end+2*n+141]
        ego,ranges,hit=torch.split(cached,[13,64,64],-1)
        target=.1*torch.sinh(3.*ego[:,:2]);distance=target.norm(dim=-1,keepdim=True)
        direction=target/(distance+1e-6)
        alignment=direction@self.directions.T
        lateral=direction[:,0,None]*self.directions[:,1]-direction[:,1,None]*self.directions[:,0]
        surface=self.local_surface(ranges,hit,features)
        # Circular positive pooling represents a spatial population receptive
        # field. There is no free-space mask, waypoint or candidate trajectory.
        similarity=self.directions@self.directions.T
        spread=F.softplus(self.raw_local_spread)
        kernel=torch.softmax((similarity-1.)/spread.square(),-1)
        hazard=surface@kernel.T
        goal_activity=torch.softmax(F.softplus(self.raw_local_goal)*alignment,-1)
        goal_hazard=(goal_activity*hazard).sum(-1,keepdim=True)
        logits=F.softplus(self.raw_local_goal)*alignment-F.softplus(self.raw_local_hazard)*hazard
        logits=logits+F.softplus(self.raw_local_choice)*intent.tanh()*goal_hazard*lateral
        prior_logits=logits
        logits=self.motion_goal_logits(logits,features,direction,lateral,goal_activity)
        population=torch.softmax(logits,-1)
        vector=population@self.directions
        local_direction=F.normalize(vector,dim=-1,eps=1e-6)
        local_ego=torch.cat((torch.asinh(local_direction*distance/.1)/3.,ego[:,2:]),-1)
        goal,advance,pfl2,_=self.goal(local_ego)
        front_back=original[:,0,4*n:4*n+2]
        goal=goal/(1.+F.softplus(self.raw_goal_shunt)*front_back.mean(-1,keepdim=True))
        projected=torch.cat([F.softplus(self.raw_goal_drive[i])*goal[:,:,None] for i in range(2)],-1)
        drives=original[:,:,:2*n]-old_goal+projected
        # The same local direction governs forward drive and heading error.
        common=torch.stack((front_back[:,0],front_back[:,1],advance,pfl2,
                            ego[:,4],local_direction[:,0]*self.goal.confidence(ego)),-1)
        driven=torch.cat((drives,original[:,:,2*n:4*n],common[:,None].expand(-1,2,-1),original[:,:,-2:]),-1)
        effective=torch.stack([g.mean(-1) for g in projected.split(n,-1)],1)
        prior=torch.stack([g.mean(-1) for g in old_goal.split(n,-1)],1)
        return driven,dict(local_goal_direction=local_direction,local_goal_population=population,
            local_motion_logits=logits-prior_logits,
            local_goal_hazard=goal_hazard,effective_goal_projection=effective,
            local_goal_projection_delta=effective-prior)

    def local_surface(self,ranges,hit,features):
        return hit*torch.exp(-5.*ranges/F.softplus(self.raw_local_range))

    def motion_goal_logits(self,logits,features,direction,lateral,goal_activity):
        return logits

    def dynamics(self,features,state,dt=None,with_value=True,**options):
        _,value,state,neural=super().dynamics(features,state,dt,with_value,**options)
        mean=torch.stack((neural['travel_intent'],neural['turn_intent']),-1)
        return mean,value,state,neural

    def policy(self,ego,objects,state,dt=None,with_value=True,**options):
        features,neural=self.features(ego,objects)
        mean,value,state,dynamics=self.dynamics(features,state,dt,with_value,**options)
        neural.update(dynamics)
        return mean,value,state,neural

    def motor_command(self,latent,neural):
        advance=neural['goal_amplitude']
        drive=advance*latent[:,0]-neural['velocity_feedback']
        turn=advance*latent[:,1]
        inhibition=neural['motor_base_inhibition']+(F.softplus(self.raw_turn_brake)*turn.abs())[:,None]
        populations=.5*torch.stack((drive.abs()+drive,drive.abs()-drive),-1)*torch.exp(-inhibition)
        logits=torch.stack((populations[:,0]-populations[:,1],turn),-1)
        neural.update(sampled_motor_drive=drive,sampled_motor_inhibition=inhibition,motor_logits=logits)
        return self.decode(logits)

    def motor_log_prob(self,mean,neural,action):
        """Executed pre-tanh density, including the learned transform Jacobian.

        Inverting the recorded action keeps PPO ratios correct as inhibition
        changes. Upstream-noise density alone would omit learning of braking.
        At the exact zero-goal equilibrium motor noise has no degrees of freedom.
        """
        amplitude=neural['goal_amplitude'];scale=amplitude.clamp_min(1e-8)
        inhibition=neural['motor_base_inhibition']+(
            F.softplus(self.raw_turn_brake)*action[:,1].abs())[:,None]
        selected=torch.where(action[:,0]>=0,inhibition[:,0],inhibition[:,1])
        upstream=torch.stack(((action[:,0]*selected.exp()+neural['velocity_feedback'])/scale,
                              action[:,1]/scale),-1)
        logp=torch.distributions.Normal(mean,self.log_std.exp()).log_prob(upstream).sum(-1)
        return torch.where(amplitude>0,logp+selected-2.*scale.log(),torch.zeros_like(logp))

    def step(self,ego,objects,state,dt=None,intervention=None,generator=None):
        if intervention is not None:raise ValueError('H/P interventions do not apply to the fly circuit')
        mean,_,state,neural=self.policy(ego,objects,state,dt,with_value=False,
            sample_intent=True,renewal=True,generator=generator)
        return self.motor_command(mean,neural),state,neural

    def budget(self):
        result=super().budget()
        result['deployment_parameters']+=1
        result['learning']='Renewal intention in training and deployment; local goal shared by steering/travel; motor noise precedes neural braking'
        return result


class MotionAnticipation(nn.Module):
    """Causal velocity projections into learned spatial and approach populations.

    This robot neural hypothesis covers constant-bearing approaches that do not
    activate inward angular-flow cells. It predicts sensory locations, not a
    route or candidate action. Time, receptive widths and output gains learn
    with the policy. No motion schedule or privileged dynamic label is read.
    """
    def __init__(self):
        super().__init__()
        self.raw_horizon=positive_parameter(2.)
        self.raw_width=positive_parameter(.4,2)
        self.raw_range=positive_parameter(2.)
        self.raw_speed_scale=positive_parameter(.3)
        self.raw_local_gain=positive_parameter(1.)
        self.raw_brake_gain=positive_parameter(1.)

    def forward(self,ego,objects,directions,raw_tracks=True,expected_speed=None):
        velocity=objects[...,2:4]*1.2
        speed2=velocity.square().sum(-1)
        reliability=objects[...,7]*torch.exp(-.3*objects[...,5]*2.-.3*objects[...,6])
        # Suppress the measured static-track velocity noise floor smoothly.
        # This speed scale learns; no privileged dynamic/static label is read.
        speed6=speed2.pow(3)
        moving=reliability*speed6/(speed6+F.softplus(self.raw_speed_scale).pow(6))
        lag=F.softplus(self.raw_horizon)*objects.new_tensor([0.,1./3.,2./3.,1.])
        age=objects[...,5]*2. if raw_tracks else torch.zeros_like(objects[...,5])
        center=objects[...,:2]*4.+velocity*age[...,None]
        projected=center[:,:,None,:]+velocity[:,:,None,:]*lag[None,None,:,None]
        angle=.5*torch.atan2(objects[...,10],objects[...,11]+(objects[...,7]==0))
        c,s=angle.cos(),angle.sin();half=objects[...,8:10]
        dx,dy=directions.unbind(-1)
        along=projected@directions.T
        across=projected[...,0,None]*dy-projected[...,1,None]*dx
        length=half[...,0,None]*(c[...,None]*dx+s[...,None]*dy).abs()+half[...,1,None]*(-s[...,None]*dx+c[...,None]*dy).abs()
        breadth=half[...,0,None]*(-c[...,None]*dy+s[...,None]*dx).abs()+half[...,1,None]*(s[...,None]*dy+c[...,None]*dx).abs()
        width=F.softplus(self.raw_width)
        radial=torch.exp(-(along-length[:,:,None]).clamp_min(0.)/F.softplus(self.raw_range))
        angular=torch.exp(-.5*(across/(breadth[:,:,None]+width[1])).square())
        columns=radial*angular*torch.sigmoid(along/width[0])
        columns=columns.amax(2)*moving[...,None]
        local=1.-torch.exp(-columns.sum(1))
        signed_velocity=velocity/(speed2[...,None]+F.softplus(self.raw_speed_scale).square()).sqrt()
        velocity_columns=torch.einsum('bod,boc->bcd',columns,signed_velocity)
        # Relative sensory prediction supplies a compact approach population.
        # Its learned inhibition acts upstream of the existing motor decoder.
        speed=ego[:,4]*.75 if expected_speed is None else expected_speed
        own=torch.stack((speed,torch.zeros_like(speed)),-1)
        relative=projected-own[:,None,None,:]*lag[None,None,:,None]
        extent=torch.stack((half[...,0]*c.abs()+half[...,1]*s.abs(),
                            half[...,0]*s.abs()+half[...,1]*c.abs()),-1)
        overlap=torch.exp(-.5*(relative/(extent[:,:,None]+width)).square().sum(-1))
        proximity=(overlap*torch.exp(-lag/3.)).amax(-1)*moving
        front=torch.sigmoid(center[...,0]/width[0])
        directional=torch.stack((front,1.-front),-1)
        brake=1.-torch.exp(-(proximity[...,None]*directional).sum(1))
        return local,brake,dict(anticipated_columns=local,anticipated_brake=brake,
            anticipated_velocity_columns=velocity_columns,
            motion_reliability=moving,prediction_horizon_s=lag[-1].expand(ego.shape[0]))


class FlyPredictiveNavigationNetwork(FlyLocalGoalNetwork):
    """Local-goal and motor populations share causal motion anticipation."""
    architecture='fly_circuit_v6'

    def __init__(self,parameters=None):
        super().__init__(parameters)
        self.anticipation=MotionAnticipation()

    def features(self,ego,objects):
        features,neural=super().features(ego,objects)
        local,brake,diagnostics=self.anticipation(ego,objects,self.directions,self.p.raw_tracks,self.expected_speed(ego))
        n=self.p.units
        additional=F.softplus(self.anticipation.raw_brake_gain)*brake
        features=torch.cat((features[:,:,:4*n],features[:,:,4*n:4*n+2]+additional[:,None],
                            features[:,:,4*n+2:],local[:,None].expand(-1,2,-1)),-1)
        neural.update(diagnostics)
        neural['directional_brake']=neural['directional_brake']+additional
        neural['braking_drive']=neural['directional_brake'].mean(-1)
        return features,neural

    def expected_speed(self,ego):
        return None

    def local_surface(self,ranges,hit,features):
        return super().local_surface(ranges,hit,features)+F.softplus(self.anticipation.raw_local_gain)*features[:,0,-64:]

    def budget(self):
        result=super().budget()
        result['learning']='Renewal intent; learned causal motion anticipation enters local goal and motor inhibition; no external action rule'
        return result


class FlyForecastNavigationNetwork(FlyLocalGoalNetwork):
    """Forecast moving surfaces for goal competition, retain current braking.

    A moving object is not a wall occupying its entire future sweep at once.
    The existing local-goal population instead receives a velocity-conditioned
    sensory projection. This predicts input surfaces, never candidate actions.
    """
    architecture='fly_circuit_v7'

    def __init__(self,parameters=None):
        super().__init__(parameters)
        self.raw_forecast_time=positive_parameter(2.)
        self.raw_motion_scale=positive_parameter(.3)
        self.raw_approach_width=positive_parameter(.4,2)
        self.raw_approach_gain=positive_parameter(3.)

    def features(self,ego,objects):
        features,neural=super().features(ego,objects)
        velocity=objects[...,2:4]*1.2
        speed6=velocity.square().sum(-1).pow(3)
        reliability=objects[...,7]*torch.exp(-.3*objects[...,5]*2.-.3*objects[...,6])
        moving=reliability*speed6/(speed6+F.softplus(self.raw_motion_scale).pow(6))
        horizon=F.softplus(self.raw_forecast_time)
        age=objects[...,5]*2. if self.p.raw_tracks else torch.zeros_like(objects[...,5])
        center=objects[...,:2]*4.+velocity*age[...,None]
        forecast=objects.clone()
        forecast[...,:2]=objects[...,:2]+moving[...,None]*velocity*(horizon+age)[...,None]/4.
        field=directional_field(ego,forecast,self.directions)
        # Forecast geometry replaces only the local-goal cache. Immediate
        # surface/motion steering, state updates and braking retain observations.
        n=self.p.units;cache=6*n+8+13
        features=torch.cat((features[:,:,:cache],field[:,0,None].expand(-1,2,-1),
                            field[:,4,None].expand(-1,2,-1)),-1)
        lag=horizon*objects.new_tensor([0.,1./3.,2./3.,1.])
        own=torch.stack((ego[:,4]*.75,torch.zeros_like(ego[:,4])),-1)
        relative=center[:,:,None]+(velocity-own[:,None])[:,:,None]*lag[None,None,:,None]
        angle=.5*torch.atan2(objects[...,10],objects[...,11]+(objects[...,7]==0))
        c,s=angle.cos().abs(),angle.sin().abs();half=objects[...,8:10]
        extent=torch.stack((half[...,0]*c+half[...,1]*s,half[...,0]*s+half[...,1]*c),-1)
        width=F.softplus(self.raw_approach_width)
        overlap=torch.exp(-.5*(relative/(extent[:,:,None]+width)).square().sum(-1))
        proximity=(overlap*torch.exp(-lag/3.)).amax(-1)*moving
        front=torch.sigmoid(center[...,0]/width[0])
        brake=1.-torch.exp(-(proximity[...,None]*torch.stack((front,1.-front),-1)).sum(1))
        additional=F.softplus(self.raw_approach_gain)*brake
        features=torch.cat((features[:,:,:4*n],features[:,:,4*n:4*n+2]+additional[:,None],features[:,:,4*n+2:]),-1)
        neural.update(anticipated_goal_field=field,anticipated_brake=brake,motion_reliability=moving,
                      prediction_horizon_s=horizon.expand(ego.shape[0]))
        neural['directional_brake']=neural['directional_brake']+additional
        neural['braking_drive']=neural['directional_brake'].mean(-1)
        return features,neural

    def budget(self):
        result=super().budget()
        result['learning']='Velocity-conditioned forecast surfaces replace the local-goal cache; causal relative approach inhibits travel; no action enumeration'
        return result


class FlyIntendedMotionNetwork(FlyPredictiveNavigationNetwork):
    """Approach prediction uses the unbraked neural travel request.

    Predicting only measured speed releases the danger signal as soon as the
    robot slows, allowing it to creep into a crossing object's path. Efferent
    goal drive preserves the reason to yield until proceeding becomes clear.
    """
    architecture='fly_circuit_v8'

    def expected_speed(self,ego):
        target=.1*torch.sinh(3.*ego[:,:2])
        distance=target.norm(dim=-1)
        amplitude=distance/(distance+F.softplus(self.goal.raw_distance))
        alignment=target[:,0]/(distance+1e-6)*self.goal.confidence(ego)
        motor=(F.softplus(self.raw_advance)*amplitude*alignment).tanh()
        return torch.where(motor>=0,motor*self.p.forward_limit_mps,motor*self.p.reverse_limit_mps)


class FlyMotionDirectionNetwork(FlyPredictiveNavigationNetwork):
    """Signed object motion competes with intention in the local goal population.

    Anticipated surface cells retain motion direction instead of pooling it
    entirely into unsigned danger. A learned opponent projection initially
    favors the trailing side of lateral traffic. Instantaneous surfaces,
    intention, goal and neural braking still compete; no side or action is
    forced. This connection is a robot hypothesis, not an anatomical claim.
    """
    architecture='fly_circuit_v9'

    def __init__(self,parameters=None):
        super().__init__(parameters)
        self.raw_motion_goal=positive_parameter(8.)

    def features(self,ego,objects):
        features,neural=super().features(ego,objects)
        signed=neural['anticipated_velocity_columns'].flatten(1)
        return torch.cat((features,signed[:,None].expand(-1,2,-1)),-1),neural

    def local_surface(self,ranges,hit,features):
        return FlyLocalGoalNetwork.local_surface(self,ranges,hit,features)+(
            F.softplus(self.anticipation.raw_local_gain)*features[:,0,-192:-128])

    def motion_goal_logits(self,logits,features,direction,lateral,goal_activity):
        velocity=features[:,0,-128:].reshape(-1,2,64)
        flow=(velocity*goal_activity[:,None]).sum(-1)
        cross=direction[:,0]*flow[:,1]-direction[:,1]*flow[:,0]
        return logits-F.softplus(self.raw_motion_goal)*cross[:,None]*lateral

    def budget(self):
        result=super().budget()
        result['learning']='Signed anticipated object motion competes in the learned local goal population; inherited neural motor authority'
        return result
