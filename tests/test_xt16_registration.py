"""Regression for an XT-16 scan missing between two accepted poses (Go2-W D03)."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np


@unittest.skipUnless(find_spec("pyquaternion"), "requires the pilot sensor environment")
class XT16RegistrationTests(unittest.TestCase):
    def test_one_missing_scan_and_rejected_step(self):
        from workstation.go2w_pilot.xt16_registration import OdometryFault, TimedRegistration

        estimator = SimpleNamespace(
            config=SimpleNamespace(data=SimpleNamespace(deskew=True)),
            preprocessor=Mock(), voxelize=Mock(return_value=([], [])), registration=Mock(),
            adaptive_threshold=Mock(), local_map=Mock(), last_pose=np.eye(4), last_delta=np.eye(4),
        )
        estimator.adaptive_threshold.get_threshold.return_value = 0.2
        registration = TimedRegistration(estimator, np.array([-.14543, 0., -.13312, 1.]))

        def frame(end, x):
            pose = np.eye(4)
            pose[0, 3] = x
            estimator.registration.align_points_to_map.return_value = pose
            registration.register([], np.array([end - .1, end]), end - .1, end)

        frame(1., 0.)
        frame(1.1, .08)
        frame(1.3, .24)
        self.assertAlmostEqual(estimator.registration.align_points_to_map.call_args[1]["initial_guess"][0, 3], .24)
        self.assertAlmostEqual(estimator.preprocessor.preprocess.call_args[0][2][0, 3], .08)
        frame(1.4, .32)
        self.assertAlmostEqual(estimator.registration.align_points_to_map.call_args[1]["initial_guess"][0, 3], .32)
        self.assertAlmostEqual(estimator.preprocessor.preprocess.call_args[0][2][0, 3], .08)
        with self.assertRaisesRegex(OdometryFault, "odometry jump"):
            frame(1.5, .72)
        self.assertEqual(estimator.local_map.update.call_count, 4)
        self.assertEqual(estimator.adaptive_threshold.update_model_deviation.call_count, 4)
        self.assertAlmostEqual(estimator.last_pose[0, 3], .32)
        self.assertEqual(registration.previous_end, 1.4)

    def test_planes_must_constrain_motion_and_overlap(self):
        from workstation.go2w_pilot.xt16_registration import OdometryFault, check_surface_alignment

        x, y = np.meshgrid(np.linspace(-3.2, 3.2, 81), np.linspace(-2.8, 2.8, 75))
        floor = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        with self.assertRaisesRegex(OdometryFault, "Underconstrained"):
            check_surface_alignment(floor, floor, .6)
        room = np.vstack((floor, floor[:, [2, 0, 1]] + [3., 0., 0.], floor[:, [0, 2, 1]] + [0., 2.4, 0.]))
        self.assertGreater(check_surface_alignment(room, room, .6)["weakest_axis"], .07)
        with self.assertRaisesRegex(OdometryFault, "overlap"):
            check_surface_alignment(room, room + [20., 0., 0.], .6)
