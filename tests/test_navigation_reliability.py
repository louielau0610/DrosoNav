"""Information and stopping contracts, independent of MuJoCo outcome claims."""
import unittest
import numpy as np

from common.go2w.completion import ObservedCompletion
from transient_persistent.motion_heading import MotionHeading
from transient_persistent.registered_mapping import RegisteredHeading, RegisteredParameters
from transient_persistent.sensory_mapping import LandmarkMappingEKF, MappingEKFParameters


class NavigationReliabilityTests(unittest.TestCase):
    def test_course_corrects_unknown_start_without_supplied_heading(self):
        for estimator in (RegisteredHeading('ordinary', RegisteredParameters(initial_heading_std=.08)),
                          LandmarkMappingEKF(MappingEKFParameters(initial_heading_std=.08))):
            motion = MotionHeading()
            for step in range(401):
                xy = step*.02*.5*np.array([np.cos(-.05), np.sin(-.05)])
                estimator.update(0., [], step)
                motion.update(estimator, 0., xy, [.5, 0.], step)
            self.assertLess(abs(estimator.heading+.05), .005)
            self.assertEqual(motion.accepted, 10)

    def test_stationary_reverse_and_turning_do_not_supply_course(self):
        for speed, rate, command in ((0., 0., [.5, 0.]), (-.5, 0., [-.5, 0.]), (.5, .5, [.5, .5])):
            estimator, motion = RegisteredHeading(), MotionHeading()
            for step in range(81):
                motion.update(estimator, rate, [step*.02*speed, 0.], command, step)
            self.assertEqual(motion.accepted, 0)
            self.assertEqual(estimator.heading, 0.)

    def test_heading_constraint_recalibrates_inactive_map_without_relearning(self):
        estimator = RegisteredHeading('plastic', RegisteredParameters(initial_heading_std=.08))
        entry = estimator._add('a', -.4, np.zeros(2), 0.)
        initial = entry['association'].angle()
        estimator.correct_heading(-.06, .01**2)
        self.assertAlmostEqual(entry['association'].angle()-initial, estimator.heading)
        self.assertEqual(entry['association'].updates, 1)
        self.assertGreaterEqual(np.linalg.eigvalsh(estimator.covariance).min(), -1e-10)

    def test_completion_requires_uncertainty_margin_full_speed_and_continuous_dwell(self):
        gate = ObservedCompletion(); pose = np.zeros(3)
        for _ in range(60):
            self.assertFalse(gate.update(pose, [0., 0.], 0., .06**2, pose, True))
        for _ in range(60):
            self.assertFalse(gate.update(pose, [0., .04], 0., .01**2, pose, True))
        for _ in range(60):
            gate.update(pose, [0., 0.], 0., .01**2, pose, True)
        gate.duration = 0.
        for _ in range(49):
            self.assertFalse(gate.update(pose, [0., 0.], 0., .01**2, pose, True))
        self.assertTrue(gate.update(pose, [0., 0.], 0., .01**2, pose, True))
        for _ in range(20): gate.update(pose, [.04, 0.], 0., .01**2, pose, True)
        self.assertEqual(gate.duration, 0.)

    def test_stationary_difference_noise_does_not_prevent_completion(self):
        gate = ObservedCompletion(); result = False
        for step in range(150):
            result = gate.update(np.zeros(3), [.04*(-1)**(step//2), 0.],
                                 0., .01**2, np.zeros(3), True)
        self.assertTrue(result)


if __name__ == '__main__': unittest.main()
