"""Support readout preserves active/swing authority and shared body feedback."""
import unittest

import numpy as np

from active_disturbance.sp_role_feedback import RoleFeedback, RoleParameters, CoordinationParameters
from active_disturbance.sp_roles import RoleTask, event_schedule
from active_disturbance.sp_support_experiment import protocol


class SupportTests(unittest.TestCase):
    def module(self, rule, blend):
        module = RoleFeedback('fixed', RoleParameters(position_gain=.1, movement_gain=0.),
            coordination=CoordinationParameters(mode='estimated', body_gain=.08,
                support_rule=rule, support_blend=blend))
        zero = np.zeros((4, 3))
        module.observe(zero, zero, np.array([.2, .2, .8, .2]),
            np.array([0., 1., 0., .5]), zero,
            dict(contact=np.array([1., 1., 1., .5]), velocity=np.array([.2, 0., 0.]), desired_speed=.1))
        module.correct(np.full((4, 2), .5), np.full((4, 3), .03), zero,
            np.ones((4, 3)), np.zeros(4), 1.5)
        return module

    def test_role_retains_acting_and_planned_swing_legs(self):
        module = self.module('role', 1.)
        np.testing.assert_allclose(module.last['readout_gain'], [0., 1., 1., .75])
        np.testing.assert_allclose(module.last['body_shift'], [.008, .008, .008, .004])
        np.testing.assert_allclose(module.last['shift'],
            module.last['readout_gain']*module.last['local_shift']+module.last['body_shift'])

    def test_zero_blend_preserves_legacy_output(self):
        outputs = [self.module(rule, 0.).last['increment'] for rule in ('uniform', 'contact', 'support', 'role')]
        for value in outputs[1:]:
            np.testing.assert_array_equal(value, outputs[0])

    def test_controls_separate_gain_contact_phase_and_intent(self):
        expected = dict(uniform=[0., 0., 0., 0.], contact=[0., 0., 0., .5], support=[0., 0., 1., .5])
        for rule, gains in expected.items():
            np.testing.assert_allclose(self.module(rule, 1.).last['readout_gain'], gains)

    def test_validation_separates_roles_and_forces_without_retiming_events(self):
        tasks = [RoleTask(**item) for item in protocol()['validation_tasks']]
        events = [event_schedule(task, .37, 3., .002)['items'] for task in tasks]
        for reference, roles, forces, combined in zip(*events):
            for changed in (roles, forces, combined):
                for key in ('action_start', 'action_end', 'push_start', 'slip_end'):
                    self.assertEqual(reference[key], changed[key])
            self.assertNotEqual(reference['action_leg'], roles['action_leg'])
            self.assertEqual(reference['action_leg'], forces['action_leg'])
            self.assertEqual(reference['push_force'], roles['push_force'])
            self.assertEqual(forces['push_force'], combined['push_force'])
            for event in (reference, roles, forces, combined):
                offsets = [0., .5, .5, 0.]
                self.assertNotEqual(offsets[event['action_leg']], offsets[event['support_leg']])


if __name__ == '__main__':
    unittest.main()
