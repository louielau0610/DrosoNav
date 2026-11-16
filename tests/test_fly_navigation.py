"""Controlled circuit stimuli and shared execution/learning interface checks.

These tests exercise the declared initial synaptic motif, not trained navigation
performance. Synthetic motion and obstacle switches are not MuJoCo episodes.
"""
from dataclasses import asdict
import unittest
import torch
from channel_competition.bio_navigation import encode_observation,model_from_checkpoint
from channel_competition.fly_navigation import FlyNavigationNetwork
from channel_competition.spatial_training import collect,ppo_update
from channel_competition.bio_training import sample_world,rollout


def observation(side=None,goal=(6.,0.),speed=.3,yaw_rate=0.,object_velocity=(0.,0.)):
    actors=torch.zeros(1,8,11)
    if side is not None:
        actors[0,0]=torch.tensor([1.2,side,*object_velocity,.8,0.,.03,1.,.2,.4,0.])
    return encode_observation(torch.zeros(1,3),torch.tensor([[speed,yaw_rate]]),
        torch.tensor([[*goal,0.]]),torch.tensor([[-6.,10.,-8.,8.]]),actors,
        torch.tensor([[speed,yaw_rate]]),torch.tensor([.05]),True,True,3)


class FlyCircuitTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(19)
        self.model=FlyNavigationNetwork()

    @torch.no_grad()
    def test_goal_comparison_symmetry_gain_and_zero_distance(self):
        left,_=observation(goal=(3.,3.));right,_=observation(goal=(3.,-3.))
        g,_,p2,_=self.model.goal(left);other,_,_,_=self.model.goal(right)
        self.assertGreater(float(g[0,0]),0.)
        torch.testing.assert_close(g.flip(1),other,atol=2e-6,rtol=1e-5)
        front,_=observation();back,_=observation(goal=(-6.,0.))
        self.assertGreater(float(self.model.goal(back)[2]),float(self.model.goal(front)[2])+.1)
        # The PFL2 input changes bilateral gain, not just a diagnostic label.
        with torch.no_grad():self.model.goal.raw_pfl2.fill_(-20.)
        self.assertGreater(float(g.abs().sum()),float(self.model.goal(left)[0].abs().sum()))
        zero,objects=observation(goal=(0.,0.),speed=0.)
        cmd,_,_=self.model.step(zero,objects,self.model.initial(1))
        torch.testing.assert_close(cmd,torch.zeros_like(cmd),atol=2e-6,rtol=0.)

    @torch.no_grad()
    def test_motion_direction_selectivity_and_rotation_compensation(self):
        # Equal-sized objects at +45 degrees; pure tangential motion isolates
        # back-to-front vs front-to-back from the radial closing pathway.
        field=torch.zeros(2,8,64);field[:,0]=1.
        column=39
        field[:,0,column]=.3;field[:,4:6,column]=1.;field[:,7,column]=.3
        field[:,6,column]=torch.tensor([-.4,.4])
        ego=torch.zeros(2,13)
        risk,neural=self.model.evidence(field,ego)
        self.assertGreater(float(neural['motion_columns'][0,column]),.1)
        self.assertEqual(float(neural['motion_columns'][1,column]),0.)
        self.assertGreater(float(risk[0,column]),float(risk[1,column]))
        rotating=field.clone();rotating[:,6]-=.7
        ego[:,5]=.7/1.1
        corrected,_=self.model.evidence(rotating,ego)
        torch.testing.assert_close(risk,corrected)
        # Integration check: changing only estimated yaw rate changes raw
        # geometric flow but leaves compensated object evidence unchanged.
        a,obj=observation(.5);b,_=observation(.5,yaw_rate=.4)
        _,na=self.model.features(a,obj);_,nb=self.model.features(b,obj)
        torch.testing.assert_close(na['collision_evidence'],nb['collision_evidence'])

    @torch.no_grad()
    def test_obstacles_drive_braking_and_mirrored_steering(self):
        clear,empty=observation();ego,objects=observation(.5);mirror,mobjects=observation(-.5)
        state=self.model.initial(1);other=self.model.initial(1)
        for _ in range(20):
            command,state,neural=self.model.step(ego,objects,state)
            mirrored,other,_=self.model.step(mirror,mobjects,other)
        free,_,_=self.model.step(clear,empty,self.model.initial(1))
        self.assertLess(float(command[0,0]),float(free[0,0])-.05)
        self.assertLess(float(command[0,1]),-.1)
        torch.testing.assert_close(command*command.new_tensor([1.,-1.]),mirrored,atol=3e-6,rtol=1e-5)
        for a,b in zip(state,other):torch.testing.assert_close(a.flip(1),b,atol=3e-6,rtol=1e-5)
        # Direct slowing remains when the turn-to-speed coupling is silenced.
        with torch.no_grad():self.model.raw_turn_brake.fill_(-20.)
        blocked,_,_=self.model.step(ego,objects,self.model.initial(1))
        unblocked,_,_=self.model.step(clear,empty,self.model.initial(1))
        self.assertLess(float(blocked[0,0]),float(unblocked[0,0])-.04)

    @torch.no_grad()
    def test_transient_adapts_while_sustained_activity_remains(self):
        n=self.model.p.units
        features=torch.zeros(1,2,4*n+8);features[:,0,:2*n]=1.
        state=self.model.initial(1)
        _,_,state,onset=self.model.dynamics(features,state,with_value=False)
        for _ in range(44):_,_,state,held=self.model.dynamics(features,state,with_value=False)
        self.assertGreater(float(onset['transient'][0,0].mean()),.1)
        self.assertLess(float(held['transient'][0,0].abs().mean()),.001)
        self.assertGreater(float(state[2][0,0].mean()),.5)
        _,_,state,offset=self.model.dynamics(torch.zeros_like(features),state,with_value=False)
        self.assertLess(float(offset['transient'][0,0].mean()),-.1)
        self.assertGreater(float(state[2][0,0].mean()),.5)

    @torch.no_grad()
    def test_alternating_evidence_releases_previous_turn(self):
        state=self.model.initial(1)
        for side in (-.5,.5,-.5):
            ego,obj=observation(side)
            for _ in range(15):cmd,state,neural=self.model.step(ego,obj,state)
            self.assertLess(float(cmd[0,1])*side,-.1)
        # Compare one necessary reversal with the old state's update held slow.
        old=tuple(s.detach().clone() for s in state)
        ego,obj=observation(.5)
        _,normal,_=self.model.step(ego,obj,old)
        with torch.no_grad():
            self.model.release.weight.zero_();self.model.release.bias.fill_(-20.)
        _,held,_=self.model.step(ego,obj,old)
        self.assertLess(float(normal[2][0,0].mean()),float(held[2][0,0].mean()))

    def test_checkpoint_recurrent_replay_and_existing_learner(self):
        payload=dict(architecture=self.model.architecture,parameters=asdict(self.model.p),model=self.model.state_dict())
        restored=model_from_checkpoint(payload)
        ego,obj=observation(.5)
        torch.testing.assert_close(self.model.step(ego,obj,self.model.initial(1))[0],
                                   restored.step(ego,obj,restored.initial(1))[0])
        generator=torch.Generator().manual_seed(32)
        world=sample_world(4,'cpu',generator,'motor')
        data,_=collect(self.model,world,32,generator)
        self.assertEqual(len(data['states']),3)
        state=tuple(s[16] for s in data['states'])
        mean,_,_,_=self.model.policy(data['ego'][16],data['objects'][16],state)
        logp=torch.distributions.Normal(mean,self.model.log_std.exp()).log_prob(data['latent'][16]).sum(-1)
        torch.testing.assert_close(logp,data['log_prob'][16])
        # One disposable, in-memory update verifies the adapter, not efficacy.
        result=ppo_update(self.model,torch.optim.Adam(self.model.parameters(),lr=3e-4),data,generator,epochs=1)
        self.assertEqual(result['optimizer_steps'],1)
        self.model.zero_grad(set_to_none=True)
        loss,_=rollout(self.model,world,32,generator);loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.model.parameters()))

    def test_all_core_pathways_trainable_and_critic_isolated(self):
        ego,obj=observation(.5,object_velocity=(.2,-.8))
        state=self.model.initial(1);loss=0.
        for _ in range(10):
            command,state,_=self.model.step(ego,obj,state)
            loss=loss+command.square().sum()
        loss.backward()
        for name in ('goal.raw_goal','goal.raw_goal_uncertainty','evidence.raw_motion','evidence.raw_range','raw_spatial',
                     'release.weight','raw_tau','raw_avoid_excitation','raw_avoid_inhibition',
                     'raw_brake','raw_turn','travel_readout.weight','decision_bias'):
            grad=dict(self.model.named_parameters())[name].grad
            self.assertIsNotNone(grad,name);self.assertTrue(torch.isfinite(grad).all(),name)
            self.assertGreater(float(grad.abs().sum()),0.,name)
        self.assertEqual(self.model.raw_spatial.numel(),32*self.model.p.units)
        self.assertTrue((self.model.raw_spatial.grad.abs().sum(0)>0.).all())
        self.model.zero_grad(set_to_none=True)
        torch.nn.init.constant_(self.model.critic[-1].weight,.2)
        _,value,_,_=self.model.policy(ego,obj,self.model.initial(1))
        (value-1.).square().mean().backward()
        self.assertGreater(float(self.model.critic[-1].weight.grad.abs().sum()),0.)
        for name,p in self.model.named_parameters():
            if not name.startswith('critic.'):self.assertIsNone(p.grad,name)

    @torch.no_grad()
    def test_heading_uncertainty_reaches_goal_comparison(self):
        ego,obj=observation(goal=(3.,3.));uncertain=ego.clone();uncertain[:,8]=1.
        _,precise=self.model.features(ego,obj);_,noisy=self.model.features(uncertain,obj)
        self.assertLess(float(noisy['goal_confidence']),float(precise['goal_confidence']))
        self.assertLess(float(noisy['goal_drive'].abs().sum()),float(precise['goal_drive'].abs().sum()))
        torch.testing.assert_close(noisy['collision_evidence'],precise['collision_evidence'])

    @torch.no_grad()
    def test_resting_goal_remains_equilibrium_near_surface_with_memory(self):
        ego,obj=observation(.5,goal=(0.,0.),speed=0.)
        state=self.model.initial(1)
        state[0][:,0]=.8;state[2][:,0]=.9
        self.model.decision_bias.fill_(.2)
        command,_,_=self.model.step(ego,obj,state)
        torch.testing.assert_close(command,torch.zeros_like(command))

    @torch.no_grad()
    def test_motor_inhibition_cannot_create_reverse_and_rear_brakes_reverse(self):
        n=self.model.p.units
        f=torch.zeros(1,2,4*n+8)
        f[:,:,4*n+2]=1.  # Active goal amplitude.
        f[:,:,4*n+5]=1.  # Goal ahead.
        f[:,:,4*n]=1.   # Strong front evidence.
        mean,_,_,_=self.model.dynamics(f,self.model.initial(1))
        self.assertGreater(float(mean[0,0]),0.)
        f[:,:,4*n+5]=-1.
        reverse,_,_,_=self.model.dynamics(f,self.model.initial(1))
        f[:,:,4*n+1]=1. # Adding rear evidence reduces reverse magnitude.
        restricted,_,_,_=self.model.dynamics(f,self.model.initial(1))
        self.assertLess(float(reverse[0,0]),float(restricted[0,0]))
        self.assertLess(float(restricted[0,0]),0.)

    @torch.no_grad()
    def test_stale_geometry_does_not_become_an_open_path(self):
        ego,obj=observation(.5,speed=0.)
        _,fresh=self.model.features(ego,obj)
        obj[...,5]=.5;obj[...,6]=.4
        _,stale=self.model.features(ego,obj)
        self.assertTrue((stale['surface_columns']>=fresh['surface_columns']).all())
        self.assertGreater(float(stale['directional_brake'][0,0]),float(fresh['directional_brake'][0,0]))

    def test_balanced_turn_can_learn_and_absolute_evidence_reaches_gate(self):
        n=self.model.p.units
        f=torch.zeros(1,2,4*n+8);f[:,:,4*n+2]=1.
        f.requires_grad_()
        mean,_,_,_=self.model.dynamics(f,self.model.initial(1));mean[0,1].backward()
        self.assertGreater(float(f.grad[:,:,:n].abs().max()),.001)
        self.assertGreater(float(self.model.decision_bias.grad.abs().sum()),.1)
        with torch.no_grad():
            self.model.decision_bias.fill_(.1)
            chosen,_,_,_=self.model.dynamics(f,self.model.initial(1))
            self.assertGreater(float(chosen[0,1]),.01)
            self.model.decision_bias.zero_()
            # Equal bilateral hazards cancel in the difference drive, but can
            # still change the learned gate via the retained absolute inputs.
            self.model.release.weight[:,4*n:5*n]=1./n
            clear=f.detach().clone();blocked=clear.clone()
            blocked[:,:,2*n:4*n]=.5
            _,_,_,a=self.model.dynamics(clear,self.model.initial(1))
            _,_,_,b=self.model.dynamics(blocked,self.model.initial(1))
            self.assertGreater(float(b['release_gate'].mean()),float(a['release_gate'].mean()))


if __name__=='__main__':unittest.main()
