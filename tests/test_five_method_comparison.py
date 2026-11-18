import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from common.go2.world import DynamicCourse
from channel_competition.five_method_comparison import cases, episode_diagnostics, saved_rows, summarize


class FiveMethodComparisonTests(unittest.TestCase):
    def test_fixed_cases_mirror_phase_and_persistent_motion(self):
        selected = cases()
        self.assertEqual(len(selected), 4)
        normal, mirror, shifted, shifted_mirror = [DynamicCourse(c['spec']) for c in selected]
        self.assertEqual((len(normal.actors), len(normal.obstacles)), (5, 2))
        self.assertEqual(selected[0]['seed'], selected[2]['seed'])
        self.assertGreater(np.ptp(normal.centers(0.)[:, 1]), 1.)
        for stamp in (0., 3.17, 12.31, 28.43, 59.21):
            np.testing.assert_allclose(mirror.object_centers(stamp), normal.object_centers(stamp)*[1., -1.])
            np.testing.assert_allclose(shifted.object_centers(stamp), normal.object_centers(stamp+2.), atol=1e-12)
            np.testing.assert_allclose(shifted_mirror.object_centers(stamp), shifted.object_centers(stamp)*[1., -1.])
            speeds = np.linalg.norm(normal.centers(stamp+.001)-normal.centers(stamp), axis=1)/.001
            np.testing.assert_allclose(speeds, [.40, .55, .45, .60, .50], atol=1e-10)

    def test_three_channel_speed_and_actual_moving_encounter(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'episode.npz'
            times = np.arange(101)*.02
            pose = np.column_stack([times*.5, times*0., times*0.])
            centers = np.stack([np.column_stack([times*0.+1., times*.4-.4])], axis=1)
            np.savez(source, time=times, pose=pose, object_centers=centers,
                command=np.tile([.6, .8, -.1], (len(times), 1)),
                true_twist=np.tile([.5, 0.], (len(times), 1)), true_speed_mps=times*0.+.5,
                latency_ms=times*0.+1.)
            row = dict(source=str(source), object_names=['actor'], spec=dict(start=[0, 0, 0], goal=[4, 0, 0],
                objects=[dict(name='actor', motion={})]))
            actual = episode_diagnostics(row)
            self.assertAlmostEqual(actual['mean_command_translation_mps'], 1.)
            self.assertAlmostEqual(actual['mean_actual_translation_mps'], .5)
            self.assertAlmostEqual(actual['encounters']['actor']['actor_speed_at_closest_mps'], .4)
            self.assertEqual(actual['close_moving_encounters'], 1)
            self.assertEqual(actual['low_displacement_s'], 0.)

    def test_resume_and_contact_free_is_distinct_from_safe_passage(self):
        row = dict(comparison_method='test', task='case', obstacle_task=True,
            safe_completed=False, collision_free_completed=True, collision_before_completion=False,
            collision=False, footprint_boundary_violation=True, tilt_violation=False, obstacle_passage_s=15.,
            episode_diagnostics=dict(mean_actual_translation_mps=.5, mean_command_forward_mps=.6,
                low_displacement_s=0., close_moving_encounters=2),
            motion_quality=dict(safe_prefix_object_passages={'one': True, 'two': False}),
            true_object_passages={'one': {}, 'two': {}}, decision_timing=dict(mean_ms=1.))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'episodes/test/case/result.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(row), encoding='utf-8')
            recovered = saved_rows(directory)
            self.assertEqual(len(recovered), 1)
            result = summarize(recovered, 'test', 60.)
            self.assertEqual(result['safe_obstacle_passage'], 0)
            self.assertEqual(result['collision_free_passage'], 1)
            self.assertEqual(result['mean_deadline_penalized_s'], 60.)
            self.assertIsNone(result['mean_safe_passage_s'])
            empty = dict(row, task='empty', obstacle_task=False)
            self.assertEqual(summarize([empty], 'test', 60.)['episodes'], 0)


if __name__ == '__main__':
    unittest.main()
