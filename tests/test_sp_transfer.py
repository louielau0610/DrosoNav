"""Factor isolation, four-condition interaction and calibration coverage."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from active_disturbance.sp_roles import RoleTask, event_schedule, paired_metrics
from active_disturbance.sp_transfer_experiment import experiment_protocol, designs, effective_keys, METHODS
from active_disturbance.sp_role_feedback import RoleFeedback, RoleParameters


class TransferTests(unittest.TestCase):
    def test_equal_attack_release_is_the_ordinary_filter(self):
        modules = [RoleFeedback('channels_filtered', RoleParameters(tau=.04)),
                   RoleFeedback('channels_asymmetric', RoleParameters(tau=.04, release_tau=.04))]
        zero = np.zeros((4, 3)); jac = np.tile([1., 0., 0.], (4, 1)); activity = np.full((4, 2), .5)
        for intent, reference in ((1., .1), (.3, -.1), (0., .2), (.8, -.02)):
            for module in modules:
                module.observe(zero, zero, np.full(4, .2), np.full(4, intent), zero)
                module.correct(activity, zero, jac*reference, jac, np.zeros(4), 1.5)
            np.testing.assert_allclose(modules[0].channel_state, modules[1].channel_state)

    def test_attack_release_matches_dynamic_at_nominal_context(self):
        modules = [RoleFeedback('channels', RoleParameters(tau=.125)),
                   RoleFeedback('channels_asymmetric', RoleParameters(tau=.025, release_tau=.125))]
        zero = np.zeros((4, 3)); jac = np.tile([1., 0., 0.], (4, 1)); activity = np.full((4, 2), .5)
        for intent in (1., 1., 0., 0.):
            for module in modules:
                module.observe(zero, zero, np.full(4, .2), np.full(4, intent), zero)
                module.correct(activity, zero, jac, jac, np.zeros(4), 1.5)
            np.testing.assert_allclose(modules[0].channel_state, modules[1].channel_state, atol=1e-12)

    def test_leg_assignment_preserves_event_times(self):
        p = experiment_protocol()
        reference, changed = [RoleTask(**v) for v in p['diagnostic_tasks'][:2]]
        schedules = [event_schedule(t, t.phase0, 3., .002)['items'] for t in (reference, changed)]
        for a, b in zip(*schedules):
            for key in ('action_start', 'action_end', 'push_start', 'slip_end'):
                self.assertEqual(a[key], b[key])
            self.assertNotEqual(a['action_leg'], b['action_leg'])
            self.assertNotEqual(a['support_leg'], b['support_leg'])

    def test_search_has_same_number_of_effective_designs(self):
        candidates = designs()
        for method in METHODS:
            group = [c for c in candidates if c['method'] == method]
            self.assertEqual(len(group), 12)
            self.assertEqual(len({tuple(c['parameters'][k] for k in effective_keys(method)) for c in group}), 12)
        p = experiment_protocol()
        self.assertEqual(len({t['phase0'] for t in p['development_tasks']}), 4)
        self.assertTrue(set(p['development_seeds']).isdisjoint(p['validation_seeds']))

    def test_interaction_removes_additive_active_and_passive_responses(self):
        t = np.arange(60)*.01; zero = np.zeros((60, 8))
        active = zero.copy(); active[10:, 1] = .1
        passive = zero.copy(); passive[10:30, 0] = .05
        interaction = zero.copy(); interaction[20:30, 0] = .2
        common = dict(method='base', parameter_set='test', scenario='B', seed=1, action_leg=0, disturbed_leg=2,
            events=dict(action_start=.1, action_end=.2, push_start=.1, push_end=.14, slip_end=.2))
        for extra, expected in ((zero, 0.), (interaction, .02)):
            rows = []
            with TemporaryDirectory() as directory:
                folder = Path(directory)
                for a, d, body in ((0, 0, zero), (1, 0, active), (0, 1, passive), (1, 1, active+passive+extra)):
                    name = f'C{a}{d}'; rows.append(dict(common, name=name, active=a, disturbed=d))
                    np.savez(folder/(name+'.npz'), time=t, body=body,
                        feet=np.zeros((60, 4, 3)), nominal_feet=np.zeros((60, 4, 3)))
                paired_metrics(rows, folder)
            self.assertAlmostEqual(rows[-1]['body_interaction_area_m'], expected)


if __name__ == '__main__':
    unittest.main()
