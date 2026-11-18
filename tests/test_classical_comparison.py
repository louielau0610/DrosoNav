"""Shared geometry, command bounds and causal baseline interfaces."""
import unittest
from types import SimpleNamespace
import numpy as np

from channel_competition.classical_navigation import ClassicalNavigator,rectangle_gaps,tracked_boxes,observed_route
from common.go2.geometry import FOOTPRINT,rectangle,polygon_clearance


class ClassicalComparisonTests(unittest.TestCase):
    def setUp(self):
        self.course=SimpleNamespace(goal=np.array([4.,0.,0.]),limits=[-3.,6.,-4.,4.])

    def test_all_methods_move_and_obey_common_limits_without_scene_access(self):
        tracks=SimpleNamespace(tracks={})
        for method in ('apf','dwa','mppi'):
            nav=ClassicalNavigator(self.course,method,seed=11,
                parameters=dict(mppi_samples=64,mppi_iterations=1))
            command=nav.command(np.zeros(3),np.zeros(2),.01,tracks,0)
            self.assertTrue(np.isfinite(command).all(),method)
            self.assertGreater(command[0],0.,method)
            self.assertTrue((command>=nav.lower).all() and (command<=nav.upper).all(),method)
            np.testing.assert_array_equal(nav.command(np.zeros(3),np.zeros(2),.01,tracks,1),command)
            self.assertEqual(nav.updates,1)

    def test_collision_geometry_has_correct_sign_and_conservative_positive_gap(self):
        boxes=np.array([[1.,.1,.2,.7,.4]])
        poses=np.array([[0.,0.,0.],[.8,.1,.3],[1.,1.5,-.6]])
        gap=rectangle_gaps(poses,boxes,[-5.,5.,-5.,5.])
        for pose,measured in zip(poses,gap):
            exact=polygon_clearance(rectangle(pose[:2],FOOTPRINT,pose[2]),
                                    rectangle(boxes[0,:2],boxes[0,2:4],boxes[0,4]))
            self.assertEqual(measured>0,exact>0)
            if exact>0:self.assertLessEqual(measured,exact+1e-9)

    def test_tracks_use_only_causal_nearest_observations_and_limit_slots(self):
        tracks=SimpleNamespace(tracks={str(i):dict(x=np.array([i+1.,0.,9.,9.,9.,9.]),
               half_size=np.array([.2,.4]),yaw=.1,step=7) for i in range(10)})
        boxes,identities=tracked_boxes(tracks,np.zeros(3))
        self.assertEqual(identities,[str(i) for i in range(8)])
        self.assertEqual(boxes.shape,(8,8))
        np.testing.assert_allclose(boxes[:,0],np.arange(1.,9.))

    def test_observed_route_bypasses_a_wall_and_projects_progress(self):
        boxes=np.array([[2.,.6,.2,1.4,0.]])
        route=observed_route(np.zeros(2),np.array([4.,0.]),boxes,[-1.,5.3,-2.8,2.8])
        self.assertIsNotNone(route)
        at_wall=route[(route[:,0]>1.6)&(route[:,0]<2.4)]
        self.assertTrue((at_wall[:,1]<-1.3).all())
        nav=ClassicalNavigator(self.course,'mppi');nav.route=route
        remaining,cross=nav.route_distance(np.array([[0.,0.],[4.,0.]]))
        self.assertGreater(remaining[0],remaining[1])
        np.testing.assert_allclose(cross,0.,atol=1e-8)


if __name__=='__main__':unittest.main()
