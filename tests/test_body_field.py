"""Body-clearance sensory regression; these checks do not prove navigation."""
from dataclasses import asdict
import unittest
import torch

from channel_competition.bio_navigation import BioParameters,encode_observation,model_from_checkpoint
from channel_competition.fly_navigation import FlyBodyFieldNetwork,FlyNormalizedMotionNetwork,FlyBoundaryFieldNetwork,FlyFrontalMotionNetwork,FlyGoalMemoryNetwork,FlyTopographicMotionNetwork


class BodyFieldTests(unittest.TestCase):
    def test_map_edge_field_accounts_for_the_same_learned_body_extent(self):
        model=FlyBoundaryFieldNetwork(BioParameters(object_slots=8))
        objects=torch.zeros(1,8,11)
        ego,encoded=encode_observation(torch.tensor([[0.,.45,0.]]),torch.zeros(1,2),
            torch.tensor([[5.,.45,0.]]),torch.tensor([[-2.,8.,-3.,1.]]),objects,
            torch.zeros(1,2),torch.tensor([.03]),True,True,3)
        old=FlyBodyFieldNetwork.body_field(model,ego,encoded)
        updated=model.body_field(ego,encoded)
        up=model.directions[:,1]>.995
        difference=5.*(old[0,0,up]-updated[0,0,up])
        self.assertGreater(float(difference.min().detach()),.31)
        self.assertLess(float(difference.max().detach()),.33)
        updated[0,0,up].sum().backward()
        self.assertGreater(float(model.raw_body_extent.grad.abs().sum()),0.)

    def test_frontal_context_preserves_approach_braking_and_ahead_motion(self):
        from tests.test_motion_anticipation import observation
        model=FlyFrontalMotionNetwork(BioParameters(object_slots=8))
        reference=FlyBoundaryFieldNetwork(model.p)
        reference.load_state_dict({k:v for k,v in model.state_dict().items() if k!='raw_motion_near_width'})
        for x in (.1,2.):
            ego,objects=observation((x,-1.),(0.,.6))
            _,old=reference.features(ego,objects);_,updated=model.features(ego,objects)
            torch.testing.assert_close(updated['anticipated_brake'],old['anticipated_brake'])
            torch.testing.assert_close(updated['anticipated_columns'],old['anticipated_columns'])
            ratio=updated['normalized_velocity_columns'].abs().max()/old['normalized_velocity_columns'].abs().max()
            if x<1.:
                self.assertLess(float(ratio.detach()),.25)
                updated['normalized_velocity_columns'].sum().backward()
                self.assertGreater(float(model.raw_motion_near_width.grad.abs()),0.)
            else:self.assertGreater(float(ratio.detach()),.95)
        restored=model_from_checkpoint(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict()))
        self.assertIsInstance(restored,FlyFrontalMotionNetwork)

    def test_opposing_traffic_retains_spatial_motion_instead_of_cancelling(self):
        from tests.test_motion_anticipation import observation
        model=FlyTopographicMotionNetwork(BioParameters(object_slots=8))
        ego,objects=observation((1.6,.8),(0.,-.5))
        _,mirror=observation((1.6,-.8),(0.,.5));objects[:,1]=mirror[:,0]
        features,_=model.features(ego,objects)
        direction=torch.tensor([[1.,0.]])
        alignment=direction@model.directions.T
        goal=torch.softmax(torch.nn.functional.softplus(model.raw_local_goal)*alignment,-1)
        velocity=features[:,0,-128:].reshape(1,2,64)
        pooled=(velocity*goal[:,None]).sum(-1)
        self.assertLess(float(pooled[0,1].abs().detach()),1e-5)
        delta=model.motion_goal_logits(torch.zeros(1,64),features,direction,model.directions[:,1][None],goal)
        self.assertGreater(float(delta.abs().max().detach()),.05)
        torch.testing.assert_close(delta,delta.flip(-1),atol=1e-5,rtol=1e-5)
        delta.square().mean().backward()
        self.assertGreater(float(model.raw_motion_spread.grad.abs()),1e-5)

    def test_center_ray_clear_but_body_field_retains_wall_and_gradient(self):
        torch.set_num_threads(1)
        model=FlyBodyFieldNetwork(BioParameters(object_slots=8))
        objects=torch.zeros(1,8,11)
        # Wall top is y=0.1; center at y=0.3 has a clear forward ray,
        # while the known 0.32 m half-width still reaches the wall.
        objects[0,0]=torch.tensor([1.2,-.4,0.,0.,.6,.14,.02,1.,.18,.5,0.])
        ego,encoded=encode_observation(torch.tensor([[0.,.3,0.]]),torch.zeros(1,2),
            torch.tensor([[5.,.3,0.]]),torch.tensor([[-2.,8.,-4.,4.]]),objects,
            torch.zeros(1,2),torch.tensor([.03]),True,True,3)
        _,neural=model.features(ego,encoded)
        front=model.directions[:,0]>.995
        self.assertGreater(float(neural['directional_field'][0,0,front].min()),.9)
        self.assertLess(float(neural['local_body_field'][0,0,front].max().detach()),.3)
        neural['local_body_field'][0,0,front].sum().backward()
        self.assertTrue(torch.isfinite(model.raw_body_extent.grad).all())
        self.assertGreater(float(model.raw_body_extent.grad.abs().sum()),0.)

    @torch.no_grad()
    def test_body_field_checkpoint_preserves_controller(self):
        torch.manual_seed(29)
        model=FlyBodyFieldNetwork(BioParameters(object_slots=8))
        payload=dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict())
        loaded=model_from_checkpoint(payload)
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value,loaded.state_dict()[key])

    def test_motion_population_is_bounded_and_learnable_with_multiple_sources(self):
        from tests.test_motion_anticipation import observation
        model=FlyNormalizedMotionNetwork(BioParameters(object_slots=8))
        ego,objects=observation((1.4,.6),(0.,-.6))
        objects=objects[:,:1].expand(-1,8,-1).clone()
        _,neural=model.features(ego,objects)
        raw=neural['anticipated_velocity_columns'].norm(dim=1)
        normalized=neural['normalized_velocity_columns'].norm(dim=1)
        self.assertGreater(float(raw.max().detach()),2.)
        self.assertLess(float(normalized.max().detach()),1.)
        normalized.sum().backward()
        self.assertTrue(torch.isfinite(model.raw_motion_normalization.grad))
        self.assertGreater(float(model.raw_motion_normalization.grad.abs()),0.)

    def test_goal_memory_uses_world_frame_and_hazard_releases_it(self):
        model=FlyGoalMemoryNetwork(BioParameters(object_slots=8))
        objects=torch.zeros(1,8,11)
        def sense(yaw,goal,items):
            return encode_observation(torch.tensor([[0.,0.,yaw]]),torch.zeros(1,2),
                torch.tensor([[*goal,0.]]),torch.tensor([[-20.,20.,-20.,20.]]),items,
                torch.zeros(1,2),torch.tensor([.03]),True,True,3)
        state=(*model.initial(1)[:4],torch.tensor([[1.,0.]]))
        ego,obs=sense(torch.pi/2,[5.,0.],objects)
        _,_,updated,n=model.policy(ego,obs,state,intent=torch.zeros(1,1),with_value=False)
        torch.testing.assert_close(updated[4],torch.tensor([[1.,0.]]),atol=1e-5,rtol=0.)
        torch.testing.assert_close(n['local_goal_direction'],torch.tensor([[0.,-1.]]),atol=1e-5,rtol=0.)
        ego,obs=sense(0.,[0.,5.],objects)
        mean,_,_,clear=model.policy(ego,obs,state,intent=torch.zeros(1,1),with_value=False)
        model.motor_command(mean,clear).sum().backward()
        self.assertGreater(float(model.raw_goal_memory_tau.grad.abs()),1e-5)
        objects[0,0]=torch.tensor([.8,0.,0.,0.,.8,.14,.02,1.,.1,.8,0.])
        ego,obs=sense(0.,[0.,5.],objects)
        _,_,_,blocked=model.policy(ego,obs,state,intent=torch.zeros(1,1),with_value=False)
        self.assertLess(float(blocked['local_goal_retention'].detach()),float(clear['local_goal_retention'].detach()))


if __name__=='__main__':unittest.main()
