"""Contracts for local goals, transformed motor likelihood and five encounters."""
from dataclasses import asdict
import unittest
import torch
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.bio_training import clearance,moving_objects
from channel_competition.fly_navigation import FlyLocalGoalNetwork
from channel_competition.spatial_training import NavigationProxy,collect,ppo_update,training_world,random_streams


class LocalGoalLearningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(91)
        self.model=FlyLocalGoalNetwork()

    def world(self,batch=16):
        return training_world(batch,'cpu',torch.Generator().manual_seed(92),'static_sequence',None)

    def test_motor_density_matches_autograd_change_of_variables(self):
        model=self.model.double()
        for speed in (.4,-.4):
            upstream=torch.tensor([speed,.25],dtype=torch.float64,requires_grad=True)
            neural={'goal_amplitude':torch.tensor([.7],dtype=torch.float64),
                'velocity_feedback':torch.tensor([.01],dtype=torch.float64),
                'motor_base_inhibition':torch.tensor([[.8,.3]],dtype=torch.float64)}
            def transform(x):
                model.motor_command(x[None],neural)
                return neural['motor_logits'][0]
            action=transform(upstream)
            jacobian=torch.autograd.functional.jacobian(transform,upstream)
            mean=torch.tensor([[.1,.2]],dtype=torch.float64)
            expected=torch.distributions.Normal(mean,model.log_std.exp()).log_prob(upstream).sum()-torch.linalg.slogdet(jacobian).logabsdet
            actual=model.motor_log_prob(mean,neural,action[None]).squeeze()
            torch.testing.assert_close(actual,expected)

    @torch.no_grad()
    def test_noise_respects_braking_and_zero_goal(self):
        neural={'goal_amplitude':torch.ones(2),'velocity_feedback':torch.zeros(2),
                'motor_base_inhibition':torch.tensor([[0.,0.],[2.,3.]])}
        for speed in (1.,-1.):
            command=self.model.motor_command(torch.tensor([[speed,.3],[speed,.3]]),neural)
            self.assertLess(float(command[1,0].abs()),float(command[0,0].abs()))
            self.assertEqual(bool(command[1,0]>0),speed>0)
        neural['goal_amplitude'].zero_()
        command=self.model.motor_command(torch.tensor([[5.,-3.],[-4.,6.]]),neural)
        torch.testing.assert_close(command,torch.zeros_like(command))

    def test_renewal_checkpoint_and_joint_ppo_replay(self):
        model=self.model;g=torch.Generator().manual_seed(93)
        data,_=collect(model,self.world(8),64,g,intent_exploration='renewal')
        for t in (0,31,32,63):
            state=tuple(s[t] for s in data['states'])
            mean,_,_,neural=model.policy(data['ego'][t],data['objects'][t],state,
                intent=data['intent'][t],refresh=data['refresh'][t])
            logp=model.motor_log_prob(mean,neural,data['latent'][t])+neural['intent_log_prob']
            torch.testing.assert_close(logp,data['log_prob'][t],atol=2e-5,rtol=2e-5)
        restored=model_from_checkpoint(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict()))
        ego,objects=data['ego'][0],data['objects'][0]
        a,sa,na=model.step(ego,objects,model.initial(8),generator=torch.Generator().manual_seed(94))
        b,sb,nb=restored.step(ego,objects,restored.initial(8),generator=torch.Generator().manual_seed(94))
        torch.testing.assert_close(a,b)
        self.assertIn('intent_refresh',na)
        result=ppo_update(model,torch.optim.Adam(model.parameters(),lr=3e-4),data,g,epochs=1)
        self.assertGreater(result['optimizer_steps'],0)
        for name in ('raw_local_goal','raw_local_hazard','raw_local_choice','raw_local_spread',
                     'raw_brake','raw_turn_brake','intent_target.weight','intent_timescale.weight'):
            grad=dict(model.named_parameters())[name].grad
            self.assertIsNotNone(grad,name);self.assertTrue(torch.isfinite(grad).all(),name)
            self.assertGreater(float(grad.abs().sum()),0.,name)

    def test_fifth_encounter_is_counted_only_before_failure(self):
        world=self.world(32)
        self.assertGreater(float(clearance(world['pose'],moving_objects(world,0.),world['limits']).min()),.05)
        env=NavigationProxy(world,torch.Generator().manual_seed(95),noise=False)
        fifth=torch.where(world['subtask']==4)[0]
        env.pose[fifth,0]=13.
        env.passed|=env.barriers_passed()
        self.assertTrue((env.passed[fifth].sum(-1)==4).all())
        env.pose[fifth,0]=15.
        env.passed|=env.barriers_passed()
        self.assertTrue(env.passed[fifth,4].all())
        self.assertEqual(env.metrics()['subtasks']['five']['all_barriers_passed_fraction'],1.)
        # Reset the fifth passage, end the world as failed, and ensure a later
        # geometric crossing cannot be collected as a fresh safe passage.
        env.passed[fifth,4]=False;env.finished[fifth]=True;env.failed[fifth]=True
        env.observation(self.model.p)
        env.step(torch.zeros(32,2))
        self.assertFalse(env.passed[fifth,4].any())


if __name__=='__main__':unittest.main()
