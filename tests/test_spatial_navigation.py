"""Candidate geometry, control symmetry and long-return learning contracts."""
from dataclasses import asdict
import unittest
import torch
from channel_competition.bio_navigation import encode_observation,model_from_checkpoint
from channel_competition.spatial_navigation import SpatialTurnNetwork,directional_field
from channel_competition.spatial_training import NavigationProxy,advantages,collect,ppo_update,training_world
from channel_competition.bio_training import sample_world,rollout,clearance


class SpatialNavigationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(19)
        self.model=SpatialTurnNetwork()

    def observation(self,mirror=1.):
        pose=torch.tensor([[0.,.1*mirror,.2*mirror]])
        actors=torch.zeros(1,4,11)
        actors[0,0]=torch.tensor([2.5,mirror*1.25,0.,mirror*.2,1.6,.1,.03,1.,.22,1.55,0.])
        actors[0,1]=torch.tensor([5.,mirror*-1.25,0.,0.,1.6,.2,.03,1.,.22,1.55,0.])
        return encode_observation(pose,torch.tensor([[.2,.3*mirror]]),torch.tensor([[8.,.3*mirror,0.]]),
            torch.tensor([[-1.,9.,-2.8,2.8]]),actors,torch.tensor([[.3,.2*mirror]]),torch.tensor([.1]),True,True,3)

    def test_surface_range_and_missing_objects(self):
        ego=torch.tensor([[0.,0.,0.,1.,0.,0.,0.,0.,0.,4.,4.,4.,4.]])
        objects=torch.zeros(1,4,12)
        objects[0,0]=torch.tensor([.5,0.,0.,0.,1.,0.,0.,1.,.2,1.,0.,1.])
        directions=torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
        field=directional_field(ego,objects,directions)
        torch.testing.assert_close(field[0,0],torch.tensor([1.8/5.,1.,1.,1.]))
        objects[0,0,7]=0.
        self.assertTrue((directional_field(ego,objects,directions)[0,0]==1.).all())

    def test_mirrored_evidence_mirrors_state_and_turn_with_equal_speed(self):
        ego,obj=self.observation();mirrored,mobj=self.observation(-1.)
        state=self.model.initial(1);mstate=self.model.initial(1)
        for _ in range(12):
            command,state,neural=self.model.step(ego,obj,state)
            other,mstate,mneural=self.model.step(mirrored,mobj,mstate)
        torch.testing.assert_close(neural['directional_field'].flip(-1),mneural['directional_field'],atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(command*torch.tensor([[1.,-1.]]),other)
        for a,b in zip(state,mstate):torch.testing.assert_close(a.flip(1),b)
        self.assertGreater(float(command[:,1].abs().detach().sum()),1e-6)

    def test_late_outcome_affects_first_action_advantage_across_windows(self):
        rewards=torch.zeros(96,2);rewards[80,0]=12.;rewards[20,1]=-8.
        done=torch.zeros(96,2,dtype=torch.bool);done[80:,0]=True;done[20:,1]=True
        valid=torch.ones_like(done);valid[81:,0]=False;valid[21:,1]=False
        adv,_=advantages(rewards,torch.zeros_like(rewards),done,valid)
        self.assertAlmostEqual(float(adv[0,0]),12.*.999**80,places=4)
        self.assertAlmostEqual(float(adv[0,1]),-8.*.999**20,places=4)
        self.assertEqual(float(adv[21:,1].abs().sum()),0.)

    def test_curriculum_preserves_free_starts_walls_and_ordinary_tasks(self):
        easy=training_world(32,'cpu',torch.Generator().manual_seed(21),'turning',None,.45)
        full=training_world(32,'cpu',torch.Generator().manual_seed(21),'turning',None,1.)
        a=easy['actors'];bar=(easy['subtask'][:,None]>=2)&(a[...,7]>0)&(a[...,8]<.5)
        torch.testing.assert_close((a[...,1].abs()+a[...,9])[bar],torch.full_like(a[...,9][bar],2.8))
        torch.testing.assert_close(a[~bar],full['actors'][~bar])
        self.assertGreater(float(clearance(easy['pose'],a,easy['limits']).min()),.05)

    def test_proxy_failure_ends_reward_and_factory_preserves_commands(self):
        generator=torch.Generator().manual_seed(14)
        world=sample_world(4,'cpu',generator,'motor')
        world['limits'][:,1]=world['pose'][:,0]+.1
        env=NavigationProxy(world,generator,noise=False)
        env.observation(self.model.p);env.step(torch.ones(4,2)*.5)
        self.assertTrue(env.failed.all())
        frozen=env.pose.clone()
        env.observation(self.model.p);reward,_,active=env.step(torch.ones(4,2)*.5)
        torch.testing.assert_close(env.pose,frozen)
        self.assertEqual(float(reward.abs().sum()),0.);self.assertFalse(active.any())
        restored=model_from_checkpoint(dict(architecture=self.model.architecture,
            parameters=asdict(self.model.p),model=self.model.state_dict()))
        ego,obj=self.observation()
        torch.testing.assert_close(restored.step(ego,obj,restored.initial(1))[0],
                                   self.model.step(ego,obj,self.model.initial(1))[0])

    def test_value_fitting_cannot_bypass_the_actor_update_limit(self):
        torch.nn.init.constant_(self.model.critic[-1].weight,.2)
        ego,obj=self.observation()
        _,value,_,_=self.model.policy(ego,obj,self.model.initial(1))
        (value-5.).square().mean().backward()
        self.assertGreater(float(self.model.critic[-1].weight.grad.abs().sum()),0.)
        for name,parameter in self.model.named_parameters():
            if not name.startswith('critic.'):
                self.assertIsNone(parameter.grad,name)

    def test_recurrent_update_and_motor_bootstrap_have_finite_gradients(self):
        generator=torch.Generator().manual_seed(16)
        world=sample_world(8,'cpu',generator,'motor')
        data,_=collect(self.model,world,64,generator)
        # Before mutation, replay from the collected initial state is exact.
        state=tuple(s[32] for s in data['states'])
        mean,_,_,_=self.model.policy(data['ego'][32],data['objects'][32],state)
        logp=torch.distributions.Normal(mean,self.model.log_std.exp()).log_prob(data['latent'][32]).sum(-1)
        torch.testing.assert_close(logp,data['log_prob'][32])
        metrics=ppo_update(self.model,torch.optim.Adam(self.model.parameters(),lr=3e-4),data,generator,epochs=1)
        self.assertGreater(metrics['optimizer_steps'],0)
        self.model.zero_grad(set_to_none=True)
        loss,_=rollout(self.model,world,40,generator)
        loss.backward()
        for name in ('spatial.0.weight','recurrence.weight','update_gate.weight','raw_tau','motor.2.weight'):
            grad=dict(self.model.named_parameters())[name].grad
            self.assertTrue(torch.isfinite(grad).all(),name)
            self.assertGreater(float(grad.abs().sum()),0.,name)


if __name__=='__main__':unittest.main()
