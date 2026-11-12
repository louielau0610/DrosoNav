"""Causal registration, observability and non-neural replacement contracts."""
import unittest
import numpy as np
from common.go2w.navigation import wrap
from common.go2w.landmark_sensing import LandmarkBearings
from transient_persistent.registered_mapping import RegisteredParameters, RegisteredHeading, CircularAssociation


class RegisteredMappingTests(unittest.TestCase):
    def test_plastic_projection_has_exact_circular_vector_replacement(self):
        p = RegisteredParameters()
        neural = CircularAssociation('plastic', .127, p)
        ordinary = CircularAssociation('vector', .127, p)
        for angle in np.linspace(-2.9, 2.9, 300):
            for model in (neural, ordinary):
                model.shift_reference(.013)
                model.associate(angle, .08)
            self.assertLess(abs(wrap(neural.angle()-ordinary.angle())), 1e-12)
        self.assertGreaterEqual(neural.weights.min(), 0.)

    def test_rotation_observes_bias_but_not_depth(self):
        f = RegisteredHeading()
        for k in range(1001):
            t = k*.02
            packets = [dict(step=k, observations=[dict(identity='a', bearing=float(wrap(1.1-.3*t)))])] if k%2 == 0 else []
            f.update(.306, packets, k, np.zeros(2), np.zeros(2))
        self.assertLess(abs(f.x[1]-.006), .001)
        self.assertEqual(f.x[3], 0.)
        self.assertAlmostEqual(f.covariance[3, 3], f.p.inverse_depth_std**2)
        self.assertGreaterEqual(np.linalg.eigvalsh(f.covariance).min(), -1e-10)

    def test_delayed_cue_uses_acquisition_pose(self):
        f = RegisteredHeading(parameters=RegisteredParameters(estimate_bias=False))
        f._add('a', -np.pi/2, np.zeros(2), 0.)
        # Mathematical test fixture only; experimental estimators get no depth.
        f.x[3] = .2; f.covariance[3, 3] = 0.
        sensor = LandmarkBearings(1, noise=0.)
        for k in range(101):
            position = np.array([k*.01, 0.])
            packets = sensor.sample(np.r_[position, 0.], k, {'a': [0., 5.]}, ['a'])
            f.update(0., packets, k, position, np.array([.5, 0.]))
        self.assertLess(abs(f.heading), 1e-10)

    def test_reappearance_is_gated_and_old_content_remains_retrievable(self):
        f = RegisteredHeading()
        old = f._add('a', -1., np.zeros(2), 0.)
        content = old['association'].weights.copy()
        for _ in range(11):
            self.assertIsNone(f._select('a', -.55, np.zeros(2), 0., .04))
        self.assertEqual(len(f.memories['a']), 2)
        returned = f._select('a', -1., np.zeros(2), 0., .04)
        self.assertIs(returned['entry'], old)
        np.testing.assert_array_equal(old['association'].weights, content)

    def test_first_association_preserves_joint_anchor_uncertainty(self):
        f = RegisteredHeading(initial_heading=.23)
        f.update(0., [dict(step=0, observations=[dict(identity='a', bearing=.8)])],
                 0, np.zeros(2), np.zeros(2))
        self.assertAlmostEqual(f.heading, .23)
        self.assertAlmostEqual(f.covariance[0, 2], f.p.initial_heading_std**2)
        self.assertEqual(f.last['accepted'], 0)
        for k in range(1, 20): f.update(0., [], k, np.zeros(2), np.zeros(2))
        self.assertEqual(f.memories['a'][0]['association'].updates, 1)

    def test_evicting_third_context_keeps_state_indices_and_covariance_valid(self):
        f = RegisteredHeading()
        for angle in (.4, .9, 1.4): f._add('a', -angle, np.zeros(2), 0.)
        self.assertEqual(len(f.x), 6)
        self.assertEqual([e['index'] for e in f.memories['a']], [2, 4])
        self.assertGreaterEqual(np.linalg.eigvalsh(f.covariance).min(), -1e-10)


if __name__ == '__main__': unittest.main()
