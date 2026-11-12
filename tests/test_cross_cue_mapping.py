"""Observable contrast, shared drift, remapping and sensor-boundary contracts."""
import unittest
import numpy as np
from common.go2w.landmark_sensing import LandmarkBearings
from transient_persistent.cross_cue_mapping import CrossCueHeading, CrossCueParameters


def fixture(rule='innovation'):
    f = CrossCueHeading(parameters=CrossCueParameters(anchor_rule=rule))
    f._add('a', -.5, np.zeros(2), 0.)
    f._add('b', .8, np.zeros(2), 0.)
    for identity, bank in f.memories.items():
        bank[0]['association'].uses = 1
        f.last_active[identity] = bank[0]
    # A mathematical fixture of already learned mappings. No experimental
    # controller receives these map means/covariances from evaluation truth.
    f.covariance = np.diag([.3**2, .001**2, .01**2, .001**2, .01**2, .001**2])
    return f


class CrossCueTests(unittest.TestCase):
    def test_shared_heading_uncertainty_cancels_in_contrast(self):
        f = fixture()
        a = f._measurement(f.memories['a'][0], -.5, np.zeros(2), 0.)
        b = f._measurement(f.memories['b'][0], .8, np.zeros(2), 0.)
        variance = f._contrast(a, b)[1]
        f.covariance[0, 0] *= 100
        self.assertAlmostEqual(f._contrast(a, b)[1], variance)
        self.assertLess(variance, .001)

    def test_common_innovation_is_not_a_relative_cue_conflict(self):
        f = fixture()
        selected = f._choose({'a': -.5+.4, 'b': .8+.4}, np.zeros(2), 0., .04, set())
        self.assertEqual(len(selected), 2)
        self.assertEqual(f.conflicts, 0)
        self.assertEqual(f.creations, 2)

    def test_conflicting_cue_is_not_its_own_heading_teacher(self):
        f = fixture(); f.covariance[0, 0] = .03**2
        original = f.memories['b'][0]
        for step in range(31):
            packets = [dict(step=step, observations=[dict(identity='a', bearing=.5),
                dict(identity='b', bearing=-1.15)])] if step%2 == 0 else []
            f.update(0., packets, step, np.zeros(2), np.zeros(2))
        self.assertLess(abs(f.heading), .01)
        self.assertEqual(len(f.memories['b']), 2)
        self.assertAlmostEqual(original['association'].angle(), -.8)
        for step in range(31, 51):
            packets = [dict(step=step, observations=[dict(identity='a', bearing=.5),
                dict(identity='b', bearing=-.8)])] if step%2 == 0 else []
            f.update(0., packets, step, np.zeros(2), np.zeros(2))
        self.assertIs(f.last_active['b'], original)
        self.assertGreaterEqual(f.retrievals, 1)

    def test_familiarity_prior_can_change_anchor_choice(self):
        f = fixture('familiar')
        f.memories['a'][0]['exposure_s'] = 20.
        f._choose({'a': -.5+.25, 'b': .8}, np.zeros(2), 0., .04, set())
        self.assertEqual(f.familiar_decisions, 1)

    def test_detector_offset_is_applied_at_acquisition_without_a_label(self):
        sensor = LandmarkBearings(1, noise=0.)
        sensor.sample([0., 0., 0.], 0, {'a': [1., 0.]}, ['a'], {'a': .3})
        packets = sensor.sample([0., 0., 0.], 2, {'a': [1., 0.]}, ['a'], {})
        self.assertAlmostEqual(packets[0]['observations'][0]['bearing'], .3)
        self.assertEqual(set(packets[0]), {'step', 'observations'})
        self.assertEqual(set(packets[0]['observations'][0]), {'identity', 'bearing'})


if __name__ == '__main__': unittest.main()
