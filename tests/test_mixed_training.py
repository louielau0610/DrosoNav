"""Mixed environment motion and moving-state resets used by targeted PPO."""
import unittest

import numpy as np
import torch

from channel_competition.bio_navigation import BioParameters
from channel_competition.bio_training import moving_objects
from channel_competition.spatial_training import NavigationProxy
from common.go2.world import DynamicCourse


class MixedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.times=torch.tensor([[[0.,2.,4.,6.,100.]]])
        self.offsets=torch.tensor([[[[0.,0.],[0.,0.],[0.,2.],[0.,0.],[0.,0.]]]])
        actor=torch.zeros(1,1,11);actor[0,0,[0,4,7,8,9]]=torch.tensor([3.,.3,1.,.2,.25])
        self.world=dict(actors=actor,motion_times=self.times,motion_offsets=self.offsets,
            motion_duration=torch.tensor([[6.]]),motion_repeat=torch.tensor([[True]]),time_offset=torch.zeros(1))

    def test_proxy_motion_matches_physical_schedule_and_velocity(self):
        spec=dict(objects=[dict(name='mover',center=[3.,0.],half_size=[.2,.25],
            motion=dict(times=[0.,2.,4.,6.],offsets=[[0.,0.],[0.,0.],[0.,2.],[0.,0.]],repeat=True))])
        course=DynamicCourse(spec)
        for stamp in (0.,1.,2.5,4.5,6.5,9.):
            actor=moving_objects(self.world,stamp)[0,0]
            np.testing.assert_allclose(actor[:2],course.centers(stamp)[0],atol=1e-6)
            derivative=(course.centers(stamp+.001)-course.centers(stamp))[0]/.001
            np.testing.assert_allclose(actor[2:4],derivative,atol=1e-6)
        self.world['time_offset'].fill_(3.)
        torch.testing.assert_close(moving_objects(self.world,torch.tensor([[-.1]]))[0,0,:2],torch.tensor([3.,.9]))

    def test_nonrepeating_object_stays_at_last_position(self):
        self.world['motion_repeat'].zero_()
        actor=moving_objects(self.world,20.)[0,0]
        torch.testing.assert_close(actor[:4],torch.tensor([3.,0.,0.,0.]))

    def test_moving_reset_preserves_velocity_without_sensor_spike(self):
        self.world.update(pose=torch.zeros(1,3),goal=torch.tensor([[8.,0.,0.]]),
            limits=torch.tensor([[-3.,10.,-3.,3.]]),track_age=torch.full((1,1),.14),
            subtask=torch.zeros(1,dtype=torch.long),barrier_count=torch.zeros(1,dtype=torch.long),
            initial_velocity=torch.tensor([[.6,.1]]),initial_lateral=torch.tensor([.03]),
            previous_command=torch.tensor([[.7,.1]]))
        env=NavigationProxy(self.world,torch.Generator().manual_seed(1),noise=False)
        ego,_=env.observation(BioParameters(circuit_version=3))
        torch.testing.assert_close(ego[0,4],torch.tensor(.8))
        torch.testing.assert_close(ego[0,6],torch.tensor(.7/.75))
        torch.testing.assert_close(env.velocity,self.world['initial_velocity'])


if __name__=='__main__':unittest.main()
