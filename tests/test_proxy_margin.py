"""Positive envelope margins must not erase valid training trajectories."""
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from channel_competition.bio_navigation import BioParameters
from channel_competition.bio_training import sample_world, rollout
from channel_competition.spatial_training import NavigationProxy
from channel_competition.evaluation import episode_metrics


class ProxyMarginTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.generator=torch.Generator().manual_seed(91701)
        self.p=BioParameters()

    def world(self):
        # Two stationary fixtures: 4 cm to an obstacle, and 4 cm to a boundary.
        world=sample_world(2,'cpu',self.generator,'motor')
        world['pose']=torch.zeros(2,3);world['goal']=torch.tensor([[0.,2.,0.]]*2)
        world['actors'].zero_();world['amplitude'].zero_()
        world['actors'][0,0]=torch.tensor([.71,0.,0.,0.,1.6,0.,0.,1.,.2,1.5,0.])
        world['limits']=torch.tensor([[-2.,4.,-3.,3.],[-2.,.51,-3.,3.]])
        world['bias'].zero_();world['lag'].fill_(.0001);world['gain'].fill_(1.)
        return world

    def test_positive_margin_continues_in_both_training_paths(self):
        world=self.world()
        env=NavigationProxy(world,self.generator,noise=False)
        for _ in range(3):
            env.observation(self.p)
            reward,done,active=env.step(torch.zeros(2,2))
            self.assertFalse(done.any());self.assertTrue(active.all())
            self.assertTrue((reward>-.1).all())  # soft cost, not the -8 failure penalty
        self.assertEqual(env.metrics()['clearance_margin_warning_fraction'],1.)
        probe=SimpleNamespace(p=self.p,initial=lambda batch,device:(),
            step=lambda ego,objects,state:(ego.new_zeros(2,2),state,dict(motor_logits=ego.new_zeros(2,2))))
        _,metrics=rollout(probe,world,3,self.generator,noise=False)
        self.assertEqual(metrics['safety_failure_fraction'],0.)
        self.assertEqual(metrics['clearance_margin_warning_fraction'],1.)
        self.assertEqual(metrics['active_proxy_transitions'],6)

    def test_proxy_penetration_still_ends_and_freezes_episode(self):
        world=self.world();world['actors'][0,0,0]=.65;world['limits'][1,1]=.45
        env=NavigationProxy(world,self.generator,noise=False)
        env.observation(self.p);reward,done,_=env.step(torch.zeros(2,2))
        self.assertTrue(done.all());self.assertTrue(env.failed.all());self.assertTrue((reward<-8.).all())
        self.assertEqual(env.metrics()['collision_fraction'],.5)
        self.assertEqual(env.metrics()['footprint_boundary_violation_fraction'],.5)
        frozen=env.pose.clone()
        env.observation(self.p);reward,_,active=env.step(torch.ones(2,2))
        torch.testing.assert_close(env.pose,frozen)
        self.assertFalse(active.any());self.assertEqual(float(reward.sum()),0.)

    def test_estimated_arrival_neither_ends_early_nor_vetoes_true_arrival(self):
        world=self.world();world['actors'].zero_()
        world['success_mode']='goal_marker_overlap'
        env=NavigationProxy(world,self.generator,noise=False)
        env.observation(self.p);env.observed_arrival[:]=True
        _,done,_=env.step(torch.zeros(2,2))
        self.assertFalse(done.any())
        env.pose[:]=world['goal'];env.observed_arrival[:]=False
        reward,done,_=env.step(torch.zeros(2,2))
        self.assertTrue(done.all());self.assertTrue((reward>12.).all())
        self.assertEqual(env.metrics()['proxy_arrival_fraction'],1.)

    def test_physical_contact_and_margin_warning_are_distinct(self):
        a=dict(pose=np.array([[0.,0.,0.],[.5,0.,0.]]),true_arrival=np.ones(2,dtype=bool),
            clearance=np.array([.04,-.02]),tilt=np.zeros(2),height=np.ones(2)*.3,
            true_speed_mps=np.ones(2)*.6,heading_error=np.zeros(2),speed_error=np.zeros(2),
            latency_ms=np.ones(2),time=np.array([0.,.02]))
        course=SimpleNamespace(goal=np.array([.5,0.,0.]),limits=[-2.,3.,-3.,3.])
        contact=SimpleNamespace(collided=False,contact_steps=0)
        row=episode_metrics(a,course,contact,False,.04,30.,success_mode='goal_marker_overlap')
        self.assertTrue(row['safe_completed']);self.assertTrue(row['clearance_margin_warning'])
        self.assertFalse(row['legacy_buffered_safe_completed']);self.assertFalse(row['safety_violation'])
        contact.collided=True;contact.contact_steps=1
        row=episode_metrics(a,course,contact,True,.04,30.,success_mode='goal_marker_overlap')
        self.assertFalse(row['safe_completed']);self.assertTrue(row['safety_violation'])


if __name__=='__main__':unittest.main()
