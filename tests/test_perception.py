"""Acquisition-time geometry and anchor uncertainty of the retained sensory filter."""

import unittest
import numpy as np
from drosonav.platform.go2.heading import HeadingEstimator, HeadingParameters
from drosonav.platform.go2.landmark_sensing import LandmarkBearings
from drosonav.platform.go2.dynamic_sensing import ObstacleDetections, ObstacleTracks
from drosonav.platform.go2.motion_heading import MotionHeading, CourseParameters


class PerceptionTests(unittest.TestCase):
    def test_delayed_object_axis_estimates_relative_yaw_without_world_axis(self):
        # Synthetic translating, nonrotating objects: neither their world axes
        # nor true robot yaw are passed to the filter. A common scene rotation
        # leaves its input and estimate unchanged, preserving the initial gauge.
        outputs = []
        for scene_rotation in (0.0, 1.1):
            estimator = HeadingEstimator(
                HeadingParameters(
                    geometry=False, mapping_walk=0.0, initial_heading_std=0.08, maximum_contexts=1
                )
            )
            for step in range(501):
                t = step * 0.02
                stamp = step - 4
                packets = []
                if stamp >= 0 and stamp % 5 == 0:
                    acquired = stamp * 0.02
                    relative = (0.7 + scene_rotation) - (0.2 * acquired + scene_rotation)
                    packets = [
                        dict(step=stamp, observations=[dict(identity="unknown_box", bearing=relative)])
                    ]
                estimator.update(0.206, packets, step, np.array([0.5 * t, 0.1 * t]), np.array([0.5, 0.1]))
            outputs.append(estimator.heading)
            self.assertLess(abs(estimator.heading - 2.0), 0.01)
            self.assertLess(abs(estimator.x[1] - 0.006), 0.002)
        self.assertAlmostEqual(*outputs, places=10)

    def test_course_gate_accepts_small_gait_excursions_with_large_rate_peaks(self):
        counts = []
        for gate in ("instantaneous", "excursion"):
            estimator = HeadingEstimator()
            motion = MotionHeading(CourseParameters(turn_gate=gate))
            position = np.zeros(2)
            heading = 0.0
            previous_rate = 0.0
            for step in range(161):
                rate = 0.8 * np.sin(2 * np.pi * 3 * step * 0.02)
                if step:
                    heading += previous_rate * 0.02
                    position += 0.5 * 0.02 * np.array([np.cos(heading), np.sin(heading)])
                estimator.update(rate + 0.006, [], step, position)
                motion.update(estimator, rate + 0.006, position, [0.5, 0.0], step)
                previous_rate = rate
            counts.append(motion.accepted)
        self.assertEqual(counts[0], 0)
        self.assertGreater(counts[1], 0)

    def test_course_gate_rejects_large_turn_and_return_even_with_zero_net_turn(self):
        estimator = HeadingEstimator()
        motion = MotionHeading(CourseParameters(turn_gate="excursion"))
        position = np.zeros(2)
        heading = 0.0
        previous_rate = 0.0
        for step in range(41):
            rate = 0.8 if step < 20 else -0.8
            if step:
                heading += previous_rate * 0.02
                position += 0.5 * 0.02 * np.array([np.cos(heading), np.sin(heading)])
            estimator.update(rate, [], step, position)
            motion.update(estimator, rate, position, [0.5, 0.0], step)
            previous_rate = rate
        self.assertAlmostEqual(heading, 0.0)
        self.assertEqual(motion.accepted, 0)

    def test_long_wall_visible_surface_survives_hidden_or_distant_center(self):
        wall = dict(name="sidewall", center=[5.0, 2.95], half_size=[6.0, 0.15])
        barrier = dict(name="barrier", center=[2.5, 1.25], half_size=[0.22, 1.55])
        # Initial pose: center beyond range. Recorded approach: center occluded,
        # although the nearby wall surface is in range and unobstructed.
        for pose in ([0.0, 0.0, 0.0], [0.734, 1.968, 0.0]):
            with self.subTest(pose=pose):
                sensor = ObstacleDetections(1, noise=0.0, period=1, delay=0)
                frame = sensor.sample(np.array(pose), [], [], [barrier, wall], 0)[0]
                self.assertIn("sidewall", [d["identity"] for d in frame["detections"]])
        # A nearer wall covering the whole angular extent still occludes it.
        cover = dict(name="cover", center=[5.0, 1.9], half_size=[6.0, 0.2])
        sensor = ObstacleDetections(1, noise=0.0, period=1, delay=0)
        frame = sensor.sample(np.zeros(3), [], [], [cover, wall], 0)[0]
        self.assertEqual([d["identity"] for d in frame["detections"]], ["cover"])

    def test_static_wall_is_detected_and_occludes_actor_with_same_delay(self):
        sensor = ObstacleDetections(1, noise=0.0, period=1, delay=2)
        actor = dict(name="moving", half_size=[0.2, 0.2])
        wall = dict(name="wall", center=[2.0, 0.0], half_size=[0.2, 0.4])
        for step in range(2):
            self.assertEqual(sensor.sample(np.zeros(3), [[4.0, 0.0]], [actor], [wall], step), [])
        frames = sensor.sample(np.zeros(3), [[4.0, 0.0]], [actor], [wall], 2)
        self.assertEqual(frames[0]["step"], 0)
        self.assertEqual([d["identity"] for d in frames[0]["detections"]], ["wall"])
        np.testing.assert_allclose(frames[0]["detections"][0]["relative"], [2.0, 0.0])
        tracks = ObstacleTracks()
        tracks.update(frames, {0: (np.array([0.0, 0.0, 0.2]), 0.0)})
        np.testing.assert_allclose(tracks.tracks["wall"]["half_size"], [0.2, 0.4])
        self.assertAlmostEqual(tracks.tracks["wall"]["yaw"], 0.2)

    def test_lost_track_releases_slot_and_reappearance_reinitializes(self):
        tracks = ObstacleTracks(maximum_age_s=1.2)
        detection = dict(
            identity="object_3",
            relative=np.array([2.0, 0.0]),
            radius=0.3,
            half_size=[0.2, 0.22],
            relative_yaw=0.0,
        )
        history = {0: (np.zeros(3), 0.0), 62: (np.zeros(3), 0.0)}
        tracks.update([dict(step=0, detections=[detection])], history)
        tracks.expire(60)
        self.assertIn("object_3", tracks.tracks)
        tracks.expire(61)
        self.assertEqual(tracks.tracks, {})
        tracks.update([dict(step=62, detections=[detection])], history)
        self.assertEqual(tracks.tracks["object_3"]["step"], 62)
        self.assertEqual(tracks.expired, 1)
        np.testing.assert_allclose(tracks.tracks["object_3"]["x"][2:], 0.0)

    def test_delayed_cue_uses_acquisition_pose(self):
        f = HeadingEstimator(HeadingParameters(estimate_bias=False))
        f._add("a", -np.pi / 2, np.zeros(2), 0.0)
        # Known depth belongs only to this geometric fixture, not the runner.
        f.x[3] = 0.2
        f.covariance[3, 3] = 0.0
        sensor = LandmarkBearings(1, noise=0.0)
        for k in range(101):
            position = np.array([k * 0.01, 0.0])
            packets = sensor.sample(np.r_[position, 0.0], k, {"a": [0.0, 5.0]}, ["a"])
            f.update(0.0, packets, k, position, np.array([0.5, 0.0]))
        self.assertLess(abs(f.heading), 1e-10)

    def test_first_association_preserves_joint_anchor_uncertainty(self):
        f = HeadingEstimator(initial_heading=0.23)
        f.update(
            0.0,
            [dict(step=0, observations=[dict(identity="a", bearing=0.8)])],
            0,
            np.zeros(2),
            np.zeros(2),
        )
        self.assertAlmostEqual(f.heading, 0.23)
        self.assertAlmostEqual(f.covariance[0, 2], f.p.initial_heading_std**2)
        self.assertEqual(f.last["accepted"], 0)
        for k in range(1, 20):
            f.update(0.0, [], k, np.zeros(2), np.zeros(2))
        self.assertEqual(f.memories["a"][0]["association"].updates, 1)


if __name__ == "__main__":
    unittest.main()
