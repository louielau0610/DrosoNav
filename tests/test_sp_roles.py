"""Role separation, causal command history and local physical perturbations."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from common.sp.control import Go2Plant
from active_disturbance.sp_roles import RoleTask, event_schedule, action_command, apply_toe_force, local_force, paired_metrics
from active_disturbance.sp_role_feedback import RoleFeedback, RoleParameters, CommandPredictor


class SPRoleTests(unittest.TestCase):
    def test_local_intent_and_four_condition_event_alignment(self):
        task = RoleTask(); plant = Go2Plant(); plant.reset(.13)
        events = event_schedule(task, plant.phase0, plant.c.frequency, plant.c.dt)
        phase, stance, _, _ = plant.gait(events['push_start'])
        self.assertFalse(stance[task.action_leg]); self.assertTrue(stance[task.support_leg])
        activity = np.full((4, 2), .5)
        command, intent = action_command(activity, events['push_start'], 1, task, events)
        np.testing.assert_array_equal(command[1:], activity[1:])
        self.assertGreater(intent[0], 0.)
        np.testing.assert_array_equal(action_command(activity, events['push_start'], 0, task, events)[0], activity)
        times = np.arange(round((task.settle+task.duration)/.002))*.002-task.settle
        self.assertEqual(sum(local_force(t, 1, task, events) != 0 for t in times), 20)

    def test_leg_gate_differs_from_global_and_sensory_all_gate(self):
        q = np.zeros((4, 3)); ones = np.ones((4, 3)); activity = np.full((4, 2), .5)
        modules = {name: RoleFeedback(name) for name in ('dynamic', 'global', 'all_gate')}
        for module in modules.values():
            module.observe(q, q, np.array([.85, .35, .35, .85]), np.zeros(4), q)
            module.correct(activity, .01*ones, ones, ones, np.zeros(4), 1.5)
        self.assertEqual(modules['dynamic'].last['gate'][2], 1.)
        self.assertLess(modules['global'].last['gate'][2], 1.)
        self.assertEqual(modules['all_gate'].last['gate'][2], 1.)
        self.assertGreater(modules['dynamic'].last['shift'][0], modules['all_gate'].last['shift'][0])

    def test_command_predictor_uses_only_previously_issued_targets(self):
        predictor = CommandPredictor(lags=2)
        before = predictor.features(np.zeros(4))
        predictor.remember(np.full((4, 3), 2.))
        after = predictor.features(np.zeros(4))
        np.testing.assert_array_equal(before[:, :6], 0.)
        np.testing.assert_array_equal(after[:, :3], 2.)
        np.testing.assert_array_equal(after[:, 3:6], 0.)

    def test_toe_force_targets_leg_and_root_but_not_other_joints(self):
        plant = Go2Plant(); plant.reset()
        apply_toe_force(plant, 2, -12.)
        generalized = plant.data.qfrc_applied.copy()
        np.testing.assert_array_equal(generalized[plant.vadr[[0, 1, 3]]], 0.)
        self.assertGreater(np.linalg.norm(generalized[plant.vadr[2]]), 0.)
        self.assertAlmostEqual(generalized[0], -12.)
        apply_toe_force(plant, 2, 0.)
        np.testing.assert_array_equal(plant.data.qfrc_applied, 0.)

    def test_recovery_clock_waits_for_low_friction_to_end(self):
        # Synthetic traces: body deviation clears before friction is restored.
        t = np.arange(50)*.01
        clean = np.zeros((50, 8)); pushed = clean.copy(); pushed[:8, 0] = .1
        row = dict(method='base', parameter_set='test', scenario='B', seed=1,
                   active=0, disturbed_leg=2, events=dict(push_start=0., push_end=.04, slip_end=.1))
        rows = [dict(row, name='clean', disturbed=0), dict(row, name='pushed', disturbed=1)]
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, body in (('clean', clean), ('pushed', pushed)):
                np.savez(folder/(name+'.npz'), time=t, body=body, feet=np.zeros((50, 4, 3)))
            paired_metrics(rows, folder)
        self.assertAlmostEqual(rows[1]['recovery_s'], 0.)


if __name__ == '__main__':
    unittest.main()
