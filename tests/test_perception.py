"""Acquisition-time geometry and anchor uncertainty of the retained sensory filter."""
import unittest
import numpy as np
from common.go2w.heading import HeadingEstimator, HeadingParameters
from common.go2w.landmark_sensing import LandmarkBearings


class PerceptionTests(unittest.TestCase):
    def test_delayed_cue_uses_acquisition_pose(self):
        f = HeadingEstimator(HeadingParameters(estimate_bias=False))
        f._add('a', -np.pi/2, np.zeros(2), 0.)
        # Known depth belongs only to this geometric fixture, not the runner.
        f.x[3] = .2; f.covariance[3, 3] = 0.
        sensor = LandmarkBearings(1, noise=0.)
        for k in range(101):
            position = np.array([k*.01, 0.])
            packets = sensor.sample(np.r_[position, 0.], k, {'a': [0., 5.]}, ['a'])
            f.update(0., packets, k, position, np.array([.5, 0.]))
        self.assertLess(abs(f.heading), 1e-10)

    def test_first_association_preserves_joint_anchor_uncertainty(self):
        f = HeadingEstimator(initial_heading=.23)
        f.update(0., [dict(step=0, observations=[dict(identity='a', bearing=.8)])],
                 0, np.zeros(2), np.zeros(2))
        self.assertAlmostEqual(f.heading, .23)
        self.assertAlmostEqual(f.covariance[0, 2], f.p.initial_heading_std**2)
        self.assertEqual(f.last['accepted'], 0)
        for k in range(1, 20):
            f.update(0., [], k, np.zeros(2), np.zeros(2))
        self.assertEqual(f.memories['a'][0]['association'].updates, 1)


if __name__=='__main__': unittest.main()
