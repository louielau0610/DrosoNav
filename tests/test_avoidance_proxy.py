"""Avoidance success terminates learning before the direction marker is reached."""
from types import SimpleNamespace
import unittest
import torch
from channel_competition.bio_navigation import BioParameters
from channel_competition.bio_training import sample_world,rollout
from channel_competition.spatial_training import NavigationProxy
from common.go2.geometry import FOOTPRINT


class AvoidanceProxyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.generator=torch.Generator().manual_seed(97291)
        self.parameters=BioParameters()

    def world(self):
        world=sample_world(1,'cpu',self.generator,'motor')
        world['pose']=torch.tensor([[0.,-1.,0.]]);world['goal']=torch.tensor([[4.,0.,0.]])
        world['limits']=torch.tensor([[-2.,6.,-3.,3.]])
        world['actors'].zero_();world['amplitude'].zero_()
        world['actors'][0,0]=torch.tensor([1.,0.,0.,0.,.283,0.,0.,1.,.2,.2,0.])
        world['bias'].zero_();world['gain'].fill_(1.);world['lag'].fill_(.0001)
        return world

    def test_clearance_success_without_goal_entry_and_without_precision_potential(self):
        world=self.world();env=NavigationProxy(world,self.generator,noise=False)
        before=env.distance.clone();env.pose[0]=torch.tensor([2.2,-1.,0.])
        env.observation(self.parameters);reward,done,_=env.step(torch.zeros(1,2))
        self.assertTrue(done.all());self.assertTrue(env.avoidance_success.all())
        self.assertFalse(env.true_arrival.any());self.assertFalse(env.failed.any())
        expected=2*(before-env.distance)-.01+12.
        torch.testing.assert_close(reward,expected)
        pose=env.pose.clone();env.observation(self.parameters)
        reward,_,active=env.step(torch.ones(1,2))
        torch.testing.assert_close(env.pose,pose);self.assertFalse(active.any())
        self.assertEqual(float(reward.sum()),0.)

    def test_empty_goal_entry_is_not_avoidance_success(self):
        world=self.world();world['actors'].zero_()
        env=NavigationProxy(world,self.generator,noise=False)
        env.pose[:]=world['goal'];env.observation(self.parameters)
        _,done,_=env.step(torch.zeros(1,2))
        self.assertFalse(done.any());self.assertTrue(env.true_arrival.all())
        self.assertEqual(env.metrics()['proxy_success_fraction'],0.)

    def test_barrier_progress_matches_completion_without_extra_margin(self):
        for rotated in (False,True):
            world=self.world();world['barrier_count']=torch.ones(1,dtype=torch.long)
            world['pose']=torch.tensor([[0.,-1.,0.]])
            world['goal']=torch.tensor([[4.,-1.,0.]])
            position=torch.tensor([1.2+FOOTPRINT[0]+.01,-1.,0.])
            if rotated:
                world['pose']=torch.tensor([[1.,0.,torch.pi/2]])
                world['goal']=torch.tensor([[1.,4.,0.]])
                world['actors'][0,0,:2]=torch.tensor([0.,1.])
                world['limits']=torch.tensor([[-3.,3.,-2.,6.]])
                position=torch.tensor([1.,1.2+FOOTPRINT[0]+.01,torch.pi/2])
            env=NavigationProxy(world,self.generator,noise=False);env.pose[0]=position
            env.observation(self.parameters);_,done,_=env.step(torch.zeros(1,2))
            self.assertTrue(done.all());self.assertTrue(env.success.all())
            self.assertTrue(env.passed[0,0])

    def test_boundary_failure_cannot_earn_passage_success(self):
        env=NavigationProxy(self.world(),self.generator,noise=False)
        env.pose[0]=torch.tensor([2.,2.9,0.]);env.observation(self.parameters)
        _,done,_=env.step(torch.zeros(1,2))
        self.assertTrue(done.all());self.assertTrue(env.failed.all())
        self.assertFalse(env.success.any())

    def test_differentiable_and_ppo_proxy_end_on_same_clearance_event(self):
        world=self.world();env=NavigationProxy(world,self.generator,noise=False)
        command=torch.tensor([[1.,0.]])
        for count in range(1,31):
            env.observation(self.parameters);_,done,_=env.step(command)
            if done.all():break
        probe=SimpleNamespace(p=self.parameters,initial=lambda batch,device:(),
            step=lambda ego,objects,state:(command,state,dict(motor_logits=command)))
        _,metrics=rollout(probe,world,30,self.generator,noise=False)
        self.assertEqual(metrics['proxy_success_fraction'],1.)
        self.assertEqual(metrics['proxy_arrival_fraction'],0.)
        self.assertEqual(metrics['active_proxy_transitions'],count)
        self.assertLess(count,30)


if __name__=='__main__':unittest.main()
