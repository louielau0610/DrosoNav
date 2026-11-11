"""Interface/causality checks for the new closed loop, not physics evidence."""
import unittest

import numpy as np

from common.go2w.navigation import (COMMAND_HIGH, COMMAND_LOW, DT, ERROR_SCALE, LocalModule,
                        Localization, PathTracker, RESIDUAL_LIMIT, SensorConfig,
                        TerminalPathTracker, reference, wrap)


class NavigationTests(unittest.TestCase):
    def test_localization_delay_and_no_future_pose_leak(self):
        config = SensorConfig(position_std_m=0, yaw_std_rad=0, gyro_std_rps=0)
        a, b = Localization(config, 2), Localization(config, 2)
        for i in range(10):
            pose = np.array([DT*i, 0., 0.])
            left = a.update(pose, 0., i)
            if i == 8:
                pose[0] += 100.
            right = b.update(pose, 0., i)
            if i < 2:
                self.assertIsNone(left)
            elif i < 10:
                np.testing.assert_array_equal(left["pose"], right["pose"])
        self.assertGreater(np.linalg.norm(a.update(np.array([.2, 0, 0]), 0., 10)["pose"]-
                                         b.update(np.array([.2, 0, 0]), 0., 10)["pose"]), 1.)

    def test_opponent_sign_symmetry_bounds_and_recovery(self):
        for method in LocalModule.methods[1:]:
            a, b = LocalModule(method), LocalModule(method)
            for _ in range(100):
                u = a.update(np.zeros(2), -ERROR_SCALE)
                v = b.update(np.zeros(2), ERROR_SCALE)
                np.testing.assert_allclose(u, -v, atol=1e-12)
                self.assertTrue(np.all(a.x >= 0) and np.all(a.x <= 1))
                self.assertTrue(np.all(np.abs(u) <= RESIDUAL_LIMIT+1e-12))
            for _ in range(200):
                u = a.update(np.zeros(2), ERROR_SCALE)
            self.assertTrue(np.all(u < 0), method)

    def test_antiwindup_includes_public_command_limits(self):
        for method in LocalModule.methods[1:]:
            module = LocalModule(method)
            for _ in range(300):
                command = module.update(COMMAND_HIGH, np.zeros(2))
                self.assertTrue(np.all(command <= COMMAND_HIGH+1e-12))
                self.assertTrue(np.all(command >= COMMAND_LOW-1e-12))
            np.testing.assert_array_equal(module.integral, np.zeros(2))

    def test_reference_mirror_and_hold_geometry(self):
        poses, twist, phases = reference()
        mirrored, _, _ = reference("mirror")
        np.testing.assert_allclose(poses[:, 0], mirrored[:, 0], atol=1e-12)
        np.testing.assert_allclose(poses[:, 1:], -mirrored[:, 1:], atol=1e-12)
        for i, phase in enumerate(phases):
            if phase.startswith("stop"):
                np.testing.assert_array_equal(poses[i], poses[i+1])


class TerminalTrackerTests(unittest.TestCase):
    def simulate(self, goal, bias=0., initial=None):
        controller = TerminalPathTracker()
        pose = np.zeros(3) if initial is None else np.array(initial, dtype=float)
        measured = np.zeros(2)
        commands = []
        stable = 0
        for _ in range(1500):
            command = controller.command(pose, np.asarray(goal), np.zeros(2), measured)
            commands.append(command.copy())
            measured = command+np.array([bias, 0.])
            forward = np.array([np.cos(pose[2]), np.sin(pose[2])])
            lateral = np.array([-np.sin(pose[2]), np.cos(pose[2])])
            # Nonholonomic rolling reference point is 10cm behind the body.
            pose[:2] += DT*(measured[0]*forward+.10*measured[1]*lateral)
            pose[2] = wrap(pose[2]+DT*measured[1])
            good = (np.linalg.norm(pose[:2]-goal[:2]) < .05 and abs(wrap(pose[2]-goal[2])) < .10
                    and abs(measured[0]) < .04 and abs(measured[1]) < .08)
            stable = stable+1 if good else 0
            if stable >= 50:
                break
        self.assertGreaterEqual(stable, 50, (pose, goal))
        commands = np.array(commands)
        self.assertTrue(np.all(commands >= COMMAND_LOW) and np.all(commands <= COMMAND_HIGH))
        return pose, commands

    def test_lateral_goal_requires_executable_turn_and_translation(self):
        for side in [-1, 1]:
            goal = np.array([0., side*.2, 0.])
            np.testing.assert_array_equal(PathTracker().command(np.zeros(3), goal, np.zeros(2)), np.zeros(2))
            pose, commands = self.simulate(goal)
            self.assertLess(np.linalg.norm(pose[:2]-goal[:2]), .05)
            self.assertGreater(np.max(np.abs(commands[:, 1])), .2)
            self.assertGreater(np.max(np.abs(commands[:, 0])), .05)

    def test_reverse_docking_and_final_heading_wrap(self):
        _, commands = self.simulate(np.array([-.15, .15, .3]))
        self.assertTrue(np.any(commands[:, 0] < -.02))
        self.simulate(np.array([.05, 0., -3.10]), initial=[0., 0., 3.10])

    def test_idle_drift_rejected_at_goal(self):
        self.simulate(np.array([0., .2, 0.]), bias=.03)

    def test_resume_moving_reference_uses_unchanged_tracker(self):
        tracker = TerminalPathTracker()
        pose = np.zeros(3)
        tracker.command(pose, np.array([0., .2, 0.]), np.zeros(2), np.zeros(2))
        target, twist = np.array([.1, .03, .2]), np.array([.5, .3])
        np.testing.assert_array_equal(tracker.command(pose, target, twist, np.zeros(2)),
                                      PathTracker().command(pose, target, twist))
        self.assertEqual(tracker.mode, "track")
        self.assertFalse(tracker.settled)


if __name__ == "__main__":
    unittest.main()
