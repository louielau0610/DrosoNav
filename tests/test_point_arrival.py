"""Marker arrival is shared by evaluation and training, without a stop gate."""
import unittest
import numpy as np
import torch
from common.go2.completion import PointArrival, goal_reached


class PointArrivalTests(unittest.TestCase):
    def test_first_qualifying_observation_arrives_regardless_of_heading(self):
        observer=PointArrival()
        self.assertTrue(observer.update(np.array([.02,0.,2.]),np.zeros(2),np.zeros(3)))
        self.assertEqual(observer.last['completion_blocked'],0)
        self.assertTrue(observer.reached([.02,0.],[0.,0.]))

    def test_marker_overlap_allows_motion_but_does_not_expand_to_whole_body(self):
        observer=PointArrival()
        self.assertFalse(observer.update(np.array([.09,0.,0.]),np.zeros(2),np.zeros(3)))
        self.assertEqual(observer.last['completion_blocked'],2)
        observer.velocity[:]=[.6,.10]
        self.assertTrue(observer.update(np.array([.07,0.,2.]),np.array([.6,.10]),np.zeros(3)))
        self.assertEqual(observer.last['completion_blocked'],0)
        self.assertGreater(observer.last['completion_speed_mps'],.6)

    def test_training_and_physics_share_marker_boundary(self):
        positions=np.array([[.08,0.,1.], [.06,.06,0.], [0.,-.079,2.]])
        expected=np.array([True,False,True])
        np.testing.assert_array_equal(goal_reached(positions,np.zeros_like(positions)),expected)
        self.assertEqual(goal_reached(torch.tensor(positions),torch.zeros(3,3)).tolist(),expected.tolist())


if __name__=='__main__':unittest.main()
