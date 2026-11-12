"""Sequence timing, world-only disturbances and reference-consistent channels."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from active_disturbance.sp_roles import RoleTask, event_schedule, action_command, world_disturbances, paired_metrics, apply_toe_forces
from active_disturbance.sp_role_feedback import RoleFeedback, RoleParameters
from active_disturbance.sp_sequence_experiment import protocol
from common.sp.control import Go2Plant


class SequenceTests(unittest.TestCase):
    def test_signed_actions_and_stance_targets_survive_phase_alignment(self):
        for values in protocol()['development_tasks']+protocol()['validation_tasks']:
            task = RoleTask(**values)
            for phase0 in (.1, .71):
                events = event_schedule(task, phase0, 3., .002)
                self.assertEqual(len(events['items']), 6)
                for event in events['items']:
                    middle = (event['action_start']+event['action_end'])/2
                    activity = np.full((4, 2), .5)
                    command, intent = action_command(activity, middle, True, task, events)
                    leg = event['action_leg']
                    self.assertAlmostEqual(command[leg, 0], .5-event['adjustment'])
                    self.assertAlmostEqual(intent[leg], 1.)
                    phase = (event['push_start']*3+phase0+[0., .5, .5, 0.][event['support_leg']])%1
                    self.assertLess(phase, .70)
                    force, friction = world_disturbances(event['push_start']+.002, True, task, events, 'B', .8)
                    self.assertEqual(force[event['support_leg']], event['push_force'])
                    self.assertEqual(friction[event['support_leg']], .08)
                force, friction = world_disturbances(events['push_start'], False, task, events, 'B', .8)
                np.testing.assert_array_equal(force, 0.)
                np.testing.assert_array_equal(friction, .8)

    def evaluate(self, method, reference, measured, strength=.85):
        module = RoleFeedback(method, RoleParameters(position_gain=0., movement_gain=.04, strength=strength))
        q = np.zeros((4, 3)); jac = np.tile([1., 0., 0.], (4, 1))
        module.observe(q, jac*measured, np.full(4, .8), np.ones(4), q)
        output = module.correct(np.full((4, 2), .5), q, jac*reference, jac, np.zeros(4), 1.5)
        return module, output

    def test_channel_encoding_preserves_exact_reference_and_fixed_limit(self):
        for method in ('channels', 'channels_static', 'channels_filtered'):
            for velocity in (-.2, 0., .2):
                module, output = self.evaluate(method, velocity, velocity)
                np.testing.assert_allclose(module.last['local_shift'], 0.)
                np.testing.assert_allclose(output, .5)
            module, _ = self.evaluate(method, .1, -.05, strength=0.)
            fixed, _ = self.evaluate('fixed', .1, -.05)
            np.testing.assert_allclose(module.last['local_shift'], fixed.last['local_shift'])

    def test_channels_preserve_opposed_motion_at_same_scalar_error(self):
        aligned, _ = self.evaluate('channels_static', .1, .05)
        reversed_motion, _ = self.evaluate('channels_static', .025, -.025)
        self.assertGreater(reversed_motion.last['movement'][0], aligned.last['movement'][0])
        self.assertLess(aligned.last['channel_gate'][0, 0], aligned.last['channel_gate'][0, 1])

    def test_simultaneous_opposed_forces_keep_both_leg_loads(self):
        plant = Go2Plant(); plant.reset()
        apply_toe_forces(plant, np.array([12., 0., 0., 0.]))
        first = plant.data.qfrc_applied.copy()
        apply_toe_forces(plant, np.array([0., 0., -12., 0.]))
        second = plant.data.qfrc_applied.copy()
        apply_toe_forces(plant, np.array([12., 0., -12., 0.]))
        np.testing.assert_allclose(plant.data.qfrc_applied, first+second)
        self.assertGreater(np.linalg.norm(plant.data.qfrc_applied[plant.vadr[[0, 2]]]), 0.)

    def test_recovery_uses_final_event_and_all_disturbed_legs(self):
        t = np.arange(100)*.01
        events = dict(push_start=.1, push_end=.14, slip_end=.2, items=[
            dict(push_start=.1, push_end=.14, slip_end=.2),
            dict(push_start=.4, push_end=.44, slip_end=.5)])
        common = dict(method='base', parameter_set='test', scenario='B', seed=1,
            active=0, disturbed_leg=0, disturbed_legs=[0, 2], events=events)
        rows = [dict(common, name='clean', disturbed=0), dict(common, name='pushed', disturbed=1)]
        feet = np.zeros((100, 4, 3)); feet[40:60, 2, 0] = .01
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, value in (('clean', np.zeros_like(feet)), ('pushed', feet)):
                np.savez(folder/(name+'.npz'), time=t, body=np.zeros((100, 8)), feet=value)
            paired_metrics(rows, folder)
        self.assertAlmostEqual(rows[1]['recovery_s'], .1)


if __name__ == '__main__':
    unittest.main()
