"""Avoidance completion does not depend on reaching or stopping at the goal."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from common.go2.completion import obstacle_region_cleared
from common.go2.world import DynamicCourse
from channel_competition.evaluation import episode_metrics,motion_metrics


class ObstacleCompletionTests(unittest.TestCase):
    def test_lateral_reversals_are_not_counted_as_yaw_reversals(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'episode.npz'
            np.savez(source,time=np.arange(4)*.02,pose=np.zeros((4,3)),mode=np.ones(4),
                latency_ms=np.ones(4),command=np.array([[.8,.3,.2],[.8,-.3,.2],
                                                      [.8,.3,-.2],[.8,-.3,-.2]]))
            row=dict(source=str(source),spec=dict(goal=[10.,0.,0.]),elapsed_s=.08,
                safe_completed=False,controller_kind='sea_nav',command_columns=['forward','lateral','yaw'])
            quality=motion_metrics(row)
            self.assertEqual(quality['whole_episode_command_turn_reversals'],1)
            self.assertEqual(quality['navigation_command_turn_reversals'],1)

    def test_rotated_direction_and_batched_torch_match_numpy(self):
        # Travel north; a ninety-degree obstacle has its long axis north.
        pose=np.array([[0.,3.48,np.pi/2],[0.,3.46,np.pi/2]])
        start=np.zeros((2,3));goal=np.array([[0.,10.,0.]]*2)
        centers=np.array([[[0.,2.]]]*2);half=np.array([[[1.,.2]]]*2)
        yaw=np.full((2,1),np.pi/2);valid=np.ones((2,1),dtype=bool)
        args=(pose,start,goal,centers,half,yaw,centers,valid)
        expected=obstacle_region_cleared(*args)
        np.testing.assert_array_equal(expected,[True,False])
        torch_result=obstacle_region_cleared(*(torch.as_tensor(a) for a in args))
        self.assertEqual(torch_result.tolist(),expected.tolist())

    def test_departing_mover_and_empty_scene_are_not_traversal(self):
        self.assertFalse(obstacle_region_cleared(np.zeros(3),np.zeros(3),np.array([10.,0.,0.]),
            np.array([[-2.,0.]]),np.array([[.2,.3]]),np.zeros(1),np.array([[2.,0.]])))
        self.assertFalse(obstacle_region_cleared(np.zeros(3),np.zeros(3),np.array([10.,0.,0.]),
            np.empty((0,2)),np.empty((0,2)),np.empty(0),np.empty((0,2))))
        # Historical rejoin resets already beyond all objects need no avoidance.
        self.assertFalse(obstacle_region_cleared(np.array([4.1,0.,0.]),np.array([4.,0.,0.]),np.array([10.,0.,0.]),
            np.array([[2.,0.]]),np.array([[.2,.3]]),np.zeros(1),np.array([[2.,0.]])))

    def test_success_prefix_ignores_goal_and_post_passage_events_only(self):
        course=DynamicCourse(dict(start=[0.,0.,0.],goal=[10.,0.,0.],limits=[-2.,12.,-3.,3.],
            objects=[dict(name='wall',center=[1.,1.],half_size=[.2,.3])]))
        a=dict(time=np.array([0.,.02,.04]),pose=np.array([[0.,0.,0.],[1.8,0.,0.],[2.,0.,0.]]),
            true_arrival=np.zeros(3,dtype=bool),clearance=np.ones(3)*.04,
            tilt=np.zeros(3),height=np.ones(3)*.3,true_speed_mps=np.ones(3)*.8,
            heading_error=np.zeros(3),speed_error=np.zeros(3),latency_ms=np.ones(3))
        contact=SimpleNamespace(collided=True,contact_steps=1,contact_events=[dict(physics_time_s=.05)])
        row=episode_metrics(a,course,contact,False,.06,60.)
        self.assertTrue(row['safe_completed']);self.assertTrue(row['collision'])
        self.assertEqual(row['obstacle_passage_s'],.04);self.assertIsNone(row['arrival_s'])
        contact.contact_events[0]['physics_time_s']=.03
        self.assertFalse(episode_metrics(a,course,contact,False,.06,60.)['safe_completed'])


if __name__=='__main__':unittest.main()
