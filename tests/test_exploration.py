"""The development suite can reach the simulator with static and moving objects."""
import unittest
from collections import Counter
import numpy as np
from pathlib import Path
import tempfile
from types import SimpleNamespace
from channel_competition.exploration import exploration_cases
from channel_competition.evaluation import motion_metrics, episode_metrics
from common.go2.world import DynamicCourse


class ExplorationTests(unittest.TestCase):
    def test_rotated_obstacle_clearance_matches_declared_geometry(self):
        spec=dict(limits=[-3.,3.,-3.,3.],objects=[
            dict(name='wall',center=[1.5,0.],half_size=[.1,1.],yaw=np.pi/2)])
        course=DynamicCourse(spec)
        self.assertAlmostEqual(course.clearance(np.zeros(3),course.centers(0.)),.03)
        spec['objects'][0]['yaw']=0.
        course=DynamicCourse(spec)
        self.assertAlmostEqual(course.clearance(np.zeros(3),course.centers(0.)),.93)

    def test_buffer_warning_is_separate_from_contact_and_boundary(self):
        course=DynamicCourse(dict(goal=[8.,0.,0.],objects=[
            dict(name='wall',center=[4.,1.],half_size=[.2,.3])]))
        a=dict(true_arrival=np.array([True,True]),clearance=np.array([.03,.02]),
            tilt=np.zeros(2),height=np.full(2,.4),pose=np.array([[8.,0.,0.],[8.,0.,0.]]),
            true_speed_mps=np.zeros(2),heading_error=np.zeros(2),speed_error=np.zeros(2),
            time=np.array([0.,.02]),latency_ms=np.ones(2))
        metrics=episode_metrics(a,course,SimpleNamespace(collided=False,contact_steps=0),True,.04,1.)
        self.assertTrue(metrics['clearance_margin_warning'])
        self.assertFalse(metrics['collision'])
        self.assertFalse(metrics['footprint_boundary_violation'])
        self.assertTrue(metrics['collision_free_completed'])
        self.assertTrue(metrics['physical_event_free_completed'])
        self.assertTrue(metrics['safe_completed'])
        self.assertFalse(metrics['legacy_buffered_safe_completed'])

    def test_three_families_fit_current_input_and_start_clear(self):
        cases = exploration_cases()
        self.assertEqual(Counter(c['spec']['family'] for c in cases),
                         {'static': 24, 'dynamic': 24, 'mixed': 24})
        self.assertEqual(len({c['spec']['name'] for c in cases}), 72)
        for case in cases:
            course = DynamicCourse(case['spec'])
            self.assertIn(len(course.objects), (3, 4))
            self.assertGreater(course.clearance(course.start, course.centers(0.)), .05)
            self.assertEqual(course.object_centers(2.).shape, (len(course.objects), 2))
            if case['spec']['family'] == 'static':
                self.assertEqual(len(course.actors), 0)
            elif case['spec']['family'] == 'dynamic':
                self.assertEqual(len(course.obstacles), 0)
            else:
                self.assertTrue(course.actors and course.obstacles)

    def test_piecewise_motion_waits_then_reopens(self):
        course = DynamicCourse(dict(objects=[
            dict(name='wall', center=[3., 1.], half_size=[.4, .2]),
            dict(name='gate', center=[3., 0.], half_size=[.2, .3],
                 motion=dict(times=[0., 4., 6.], offsets=[[0., 0.], [0., 0.], [0., 2.]]))]))
        np.testing.assert_allclose(course.centers(3.), [[3., 0.]])
        np.testing.assert_allclose(course.centers(5.), [[3., 1.]])
        np.testing.assert_allclose(course.object_centers(7.), [[3., 2.], [3., 1.]])

    def test_offset_goal_metrics_and_obstacle_free_diagnostic(self):
        course = DynamicCourse(dict(goal=[8., 1., 0.], objects=[]))
        self.assertGreater(course.clearance(course.start, course.centers(0.)), .05)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'arrival.npz'
            np.savez(source, pose=np.array([[8., 1., 0.], [8., 1., 0.]]),
                     mode=[4, 4], command=np.zeros((2, 2)), latency_ms=[1., 1.], time=[1., 1.02])
            row = dict(source=source, spec=dict(goal=[8., 1., 0.]), elapsed_s=1.04, safe_completed=True)
            quality = motion_metrics(row)
            self.assertEqual(quality['minimum_true_goal_distance_m'], 0.)
            self.assertEqual(quality['final_true_goal_distance_m'], 0.)

    def test_plane_crossing_after_boundary_violation_is_not_safe_passage(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'passage.npz'
            np.savez(source,pose=np.array([[0.,0.,0.],[1.,3.,0.],[3.,0.,0.]]),mode=[1,1,1],
                command=np.zeros((3,2)),latency_ms=[1.,1.,1.],time=[0.,.02,.04],
                clearance=[.5,-.1,.5],tilt=[0.,0.,0.])
            row=dict(source=source,spec=dict(goal=[5.,0.,0.]),elapsed_s=.06,safe_completed=False,
                contact_events=[],true_object_passages={'barrier_0':{'first_tail_clear_s':.06}})
            quality=motion_metrics(row)
            self.assertFalse(quality['safe_prefix_object_passages']['barrier_0'])


if __name__ == '__main__': unittest.main()
