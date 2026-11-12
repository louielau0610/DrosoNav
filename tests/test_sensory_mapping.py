"""Information boundaries and the actual associative mapping computation."""
import unittest
import numpy as np

from common.go2w.navigation import wrap
from common.go2w.landmark_sensing import LandmarkBearings, BearingHistory
from transient_persistent.sensory_mapping import PlasticHeadingRing, RingMappingParameters, LandmarkMappingEKF


class SensoryMappingTests(unittest.TestCase):
    def test_packet_identity_bearing_and_acquisition_time_only(self):
        sensor = LandmarkBearings(1, noise=0.)
        points = {'tag17': [0., 20.], 'tag42': [-20., 0.]}
        self.assertEqual(sensor.sample(np.array([0., 0., .2]), 0, points, ['tag17']), [])
        self.assertEqual(sensor.sample(np.zeros(3), 1, points, []), [])
        packet = sensor.sample(np.zeros(3), 2, points, [])[0]
        self.assertEqual(set(packet), {'step', 'observations'})
        self.assertEqual(packet['step'], 0)
        self.assertEqual(set(packet['observations'][0]), {'identity', 'bearing'})
        self.assertAlmostEqual(packet['observations'][0]['bearing'], np.pi/2-.2)
        self.assertEqual(sensor.sample(np.zeros(3), 4, points, [])[0]['observations'], [])

    def test_causal_transport_sign_and_empty_frame_release(self):
        history = BearingHistory()
        for k in range(3):
            packet = [dict(step=0, observations=[dict(identity='a', bearing=.7)])] if k == 2 else []
            phases, fresh, age, dt, velocity = history.update(.5, packet, k)
        self.assertAlmostEqual(phases['a'], -.7+.5*.04)
        self.assertEqual(history.update(.5, [dict(step=2, observations=[])], 4)[0], {})

    def test_joint_ekf_learns_unknown_offset_without_extra_anchor(self):
        f = LandmarkMappingEKF()
        for k in range(501):
            yaw = .5*k*.02
            packets = [dict(step=k, observations=[dict(identity='a', bearing=float(wrap(1.1-yaw)))])] if k%2 == 0 else []
            estimate = f.update(.5, packets, k)
        self.assertLess(abs(wrap(estimate['heading']-yaw)), 1e-8)
        self.assertAlmostEqual(f.x[f.indices['a']], 1.1)
        self.assertGreater(f.covariance[0, f.indices['a']], 0.)
        self.assertGreaterEqual(np.linalg.eigvalsh(f.covariance).min(), -1e-10)

    def test_actual_synapses_learn_local_association(self):
        f = PlasticHeadingRing(parameters=RingMappingParameters(cue_amplitude=1., velocity_scale=3.84))
        # Hold the post-synaptic heading population as in an association assay.
        # This tests the local rule, not navigation or online calibration.
        f.weights['a'] = np.full((32, 32), 1.5/32)
        before = f.weights['a'].copy()
        self.assertIsNone(f.predict_from_cue('a', .9)[0])
        g = f._population(.9)
        for _ in range(400):
            f._plasticity_step(.6, {'a': g}, .0025)
        near = int(np.argmin(abs(wrap(f.angles-.9))))
        opposite = (near+16)%32
        self.assertLess(f.weights['a'][0, near], before[0, near])
        self.assertGreater(f.weights['a'][0, opposite], before[0, opposite])
        self.assertGreaterEqual(f.weights['a'].min(), 0.)
        self.assertLess(abs(f.predict_from_cue('a', .9)[0]), .02)

    def test_inactive_retention_is_separate_from_original_rule(self):
        source, retained = PlasticHeadingRing(), PlasticHeadingRing(retain_inactive=True)
        initial = np.full((32, 32), .02)
        for f in (source, retained):
            f.weights['a'] = initial.copy()
            f._plasticity_step(.5, {}, .02)
        self.assertFalse(np.array_equal(source.weights['a'], initial))
        np.testing.assert_array_equal(retained.weights['a'], initial)
        # Retention never freezes the current heading activity.
        angle = retained.heading
        for k in range(50): retained.update(.5, [], k)
        self.assertGreater(wrap(retained.heading-angle), .4)

    def test_calibrated_dark_transport_and_persistence(self):
        f = PlasticHeadingRing(parameters=RingMappingParameters(velocity_scale=3.84))
        for k in range(501): estimate = f.update(.4, [], k)
        self.assertLess(abs(wrap(estimate['heading']-4.)), .025)
        held = estimate['heading']
        for k in range(501, 751): estimate = f.update(0., [], k)
        self.assertLess(abs(wrap(estimate['heading']-held)), .025)


if __name__ == '__main__': unittest.main()
