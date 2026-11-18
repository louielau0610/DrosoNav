"""Geometric/gradient checks for the proposed sensory extension, not navigation proof."""
import unittest
from dataclasses import asdict
import torch
from channel_competition.bio_navigation import BioParameters,model_from_checkpoint
from channel_competition.fly_navigation import turning_relative_projection,FlyTurningBodyNetwork,FlyAdaptiveBodyNetwork
from channel_competition.gru_navigation import BodyAwareGRUNetwork


class TurningBodyTests(unittest.TestCase):
    def test_straight_limit_and_mirrored_turn(self):
        projected=torch.tensor([[[[1.,.7],[1.,.7]]]])
        lag=torch.tensor([.2,.7]);speed=torch.tensor([.6]);yaw=torch.tensor([0.],requires_grad=True)
        linear,_=turning_relative_projection(projected,speed,yaw,lag)
        expected=projected.clone();expected[...,0]-=speed*lag
        torch.testing.assert_close(linear,expected)
        linear.sum().backward();self.assertTrue(torch.isfinite(yaw.grad).all())
        left,_=turning_relative_projection(projected,speed,torch.tensor([.8]),lag)
        mirrored=projected*torch.tensor([1.,-1.])
        right,_=turning_relative_projection(mirrored,speed,torch.tensor([-.8]),lag)
        torch.testing.assert_close(left*torch.tensor([1.,-1.]),right)

    def test_body_risk_gradients_and_checkpoint(self):
        m=FlyTurningBodyNetwork(BioParameters(object_slots=8))
        ego=torch.zeros(1,13);ego[:,0]=1.;ego[:,3]=1.;ego[:,5]=.6;ego[:,9:]=1.
        objects=torch.zeros(1,8,12);objects[0,0,:]=torch.tensor([-.1,.15,.4,-.1,.3,.07,.03,1.,.2,.3,0.,1.])
        _,n=m.features(ego,objects)
        self.assertGreater(float(n['anticipated_body_risk'][0,0].detach()),0.)
        n['anticipated_body_risk'].sum().backward()
        self.assertTrue(torch.isfinite(m.raw_body_extent.grad).all())
        restored=model_from_checkpoint(dict(architecture=m.architecture,parameters=asdict(m.p),model=m.state_dict()))
        _,other=restored.features(ego,objects)
        torch.testing.assert_close(n['anticipated_body_risk'],other['anticipated_body_risk'])

    def test_shared_gru_sensory_information(self):
        p=BioParameters(object_slots=8)
        bio=FlyAdaptiveBodyNetwork(p);gru=BodyAwareGRUNetwork(p)
        common={k:v for k,v in bio.state_dict().items() if k in gru.state_dict() and
            (k.startswith('anticipation.') or k in ('raw_body_extent','raw_motion_normalization','raw_motion_near_width','raw_body_motion_mix'))}
        gru.load_state_dict(common,strict=False)
        ego=torch.zeros(2,13);ego[:,0]=1.;ego[:,3]=1.;ego[:,5]=.4;ego[:,9:]=1.
        objects=torch.zeros(2,8,12);objects[:,0,:]=torch.tensor([.25,.1,-.3,.4,.3,.07,.03,1.,.2,.3,0.,1.])
        _,a=bio.features(ego,objects);_,b=gru.features(ego,objects)
        for name in ('local_body_field','motion_context','anticipated_columns','anticipated_brake','normalized_velocity_columns'):
            torch.testing.assert_close(a[name],b[name])
        command,_,_=gru.step(ego,objects,gru.initial(2))
        self.assertEqual(tuple(command.shape),(2,2))
        restored=model_from_checkpoint(dict(architecture=gru.architecture,parameters=asdict(p),model=gru.state_dict()))
        torch.testing.assert_close(command,restored.step(ego,objects,restored.initial(2))[0])


if __name__=='__main__':unittest.main()
