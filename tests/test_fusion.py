"""Decision-value pilot: geometry, truth boundaries and actual success rules."""
import unittest
from types import SimpleNamespace

import numpy as np

from common.go2w.obstacle_navigation import Detour, CapabilityNavigator
from channel_competition.fusion_experiment import episode_metrics, world_inputs
from channel_competition.fusion_validation import paired_effects


class FusionPilotTests(unittest.TestCase):
    def test_reference_clears_physical_obstacles_in_both_directions(self):
        for mirror, scale in ((1, 1.), (-1, .95), (1, 1.05), (1, .97), (-1, 1.03)):
            path = Detour(mirror, scale)
            self.assertGreater(min(path.clearance(p) for p in path.pose[::4]), .05)

    def test_capability_changes_speed_without_changing_goal_or_route(self):
        path = Detour()
        index = int(np.argmax(abs(path.curvature)))
        normal = dict(forward_mps=.65, left_rps=.8, right_rps=.8, brake_mps2=1., delay_s=.1)
        impaired = dict(normal, left_rps=.2, right_rps=.2)
        planners = [CapabilityNavigator(path), CapabilityNavigator(path)]
        for planner, state in zip(planners, (normal, impaired)):
            self.assertGreaterEqual(planner.tracker.terminal_parameters['settle_duration_s'], .6+.04)
            planner.index = index
            planner.command(path.pose[index], np.array([.3, 0.]), state)
        self.assertLess(planners[1].last['planned_speed_mps'], planners[0].last['planned_speed_mps'])
        np.testing.assert_array_equal(planners[0].path.goal, planners[1].path.goal)

    def test_world_events_restore_without_controller_time(self):
        spec = dict(events=[dict(kind='cue', onset=2., duration=3., source=1, value=.4),
                            dict(kind='drive', onset=2., duration=3., value=.2)])
        offsets, gain, _ = world_inputs(spec, 3.)
        np.testing.assert_array_equal(offsets, [0., .4]); self.assertEqual(gain, .2)
        offsets, gain, _ = world_inputs(spec, 5.)
        np.testing.assert_array_equal(offsets, [0., 0.]); self.assertEqual(gain, 1.)

    def test_estimated_completion_does_not_override_physical_dwell_or_collision(self):
        path = Detour()
        a = dict(pose=np.array([path.goal, path.goal]), true_dwell_s=np.array([.2, .4]),
            clearance=np.ones(2), tilt=np.zeros(2), height=np.ones(2)*.4,
            heading_error=np.zeros(2), speed_error=np.zeros(2), time=np.arange(2)*.02, latency_ms=np.ones(2))
        contact = SimpleNamespace(collided=False, contact_steps=0)
        row = episode_metrics(a, path, contact, True, 20.)
        self.assertFalse(row['completed']); self.assertEqual(row['penalized_time_s'], 45.)
        a['true_dwell_s'][-1] = .8; contact.collided = True
        row = episode_metrics(a, path, contact, True, 20.)
        self.assertTrue(row['completed']); self.assertFalse(row['safe_completed'])

    def test_paired_analysis_keeps_failed_cases_and_seed_blocks(self):
        # Synthetic analysis fixture: one of two tasks fails for method a.
        rows = [dict(method=method, task=task, seed=seed, safe_completed=not(method == 'a' and task == 'hard'), elapsed_s=10.)
                for seed in (1, 2) for task in ('easy', 'hard') for method in ('a', 'b')]
        effect = paired_effects(rows, [('a', 'b')], [1, 2], repetitions=20)[0]
        self.assertEqual(effect['pairs'], 4)
        self.assertEqual(effect['safe_success_difference'], -.5)
        self.assertEqual(effect['safe_penalized_time_difference_s'], 17.5)
        self.assertEqual(effect['safe_success_losses'], 2)
        self.assertEqual(effect['time_interval_s'], [17.5, 17.5])


if __name__ == '__main__': unittest.main()
