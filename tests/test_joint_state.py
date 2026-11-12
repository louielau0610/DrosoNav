"""Synthetic sensor/actuation separation and episode-level analysis contracts."""
import unittest
import numpy as np

from common.go2w.navigation import DT, LocalModule, wrap
from common.go2w.obstacle_navigation import CapabilityNavigator, Detour
from transient_persistent.joint_state import JointMotionFilter, MotionStateFilter, SeparatedMotionFilter
from channel_competition.joint_experiment import paired_safety_efficiency, episode_rate_intervals


class JointStateTests(unittest.TestCase):
    def test_delayed_cues_and_body_change_have_separate_estimates(self):
        # Synthetic, exactly specified dynamics; not robot performance evidence.
        models = [dict(efficiency=.3, coefficients=[[.9, .025], [.9, .025]]),
                  dict(efficiency=1., coefficients=[[.8, .2], [.8, .2]])]
        library = dict(models=models, process_variance=[1e-6, 1e-6, 1e-6, 1e-4, 1e-3])
        f = JointMotionFilter(library, cue_variance_rate=.03)
        state = np.zeros(5); queue = {}; previous = np.zeros(2); records = []
        for step in range(700):
            t = step*DT
            if step % 2 == 0:
                queue[step] = dict(step=step, position=state[:2].copy(),
                    yaw=wrap(state[2]+np.array([.5 if 3 <= t < 6 else 0., 0.])), valid=np.ones(2, bool))
            estimate = f.update(state[4], queue.get(step-2), previous, step)
            if step < 2: self.assertIsNone(estimate)
            if estimate is not None:
                records.append([t, abs(wrap(estimate['pose'][2]-state[2])), estimate['bias'][1], estimate['efficiency']])
            previous = np.array([.5+.15*np.sin(2*t), .4*np.sin(1.2*t)])
            coefficients = np.array(models[int(not 6 <= t < 10)]['coefficients'])
            state[:2] += DT*state[3]*np.array([np.cos(state[2]), np.sin(state[2])])
            state[2] = wrap(state[2]+DT*state[4])
            state[3:5] = coefficients[:, 0]*state[3:5]+coefficients[:, 1]*previous
        a = np.asarray(records)
        self.assertLess(a[a[:, 0] > 4, 1].max(), .08)
        self.assertGreater(a[(a[:, 0] > 4) & (a[:, 0] < 5.5), 2].mean(), .35)
        self.assertLess(a[(a[:, 0] > 7) & (a[:, 0] < 9.5), 3].mean(), .55)
        self.assertGreater(a[a[:, 0] > 12, 3].mean(), .8)
        self.assertGreaterEqual(np.linalg.eigvalsh(f.covariances).min(), -1e-10)

    def test_safety_denominator_and_conditional_time_are_separate(self):
        rows = []
        for seed in (1, 2):
            for task in ('easy', 'hard'):
                for method in ('a', 'b'):
                    failed = method == 'a' and task == 'hard'
                    rows.append(dict(method=method, task=task, seed=seed,
                        safe_completed=not failed, collision=failed, safety_violation=failed,
                        elapsed_s=8. if method == 'a' else 10.))
        result = paired_safety_efficiency(rows, 'a', 'b', repetitions=20)
        self.assertEqual(result['seed_blocks'], 2)
        self.assertEqual(result['pairs'], 4)
        self.assertEqual(result['rate_differences']['safe_completed'], -.5)
        self.assertEqual(result['paired_safe_episodes'], 2)
        self.assertEqual(result['paired_safe_time_difference_s'], -2.)

    def test_body_scores_are_optional_for_state_and_navigation(self):
        # Same synthetic observations, very different body libraries. This is
        # the specific computational separation the comparator claims to have.
        library = dict(models=[dict(efficiency=.2, coefficients=[[.9, .02], [.9, .02]]),
                               dict(efficiency=1., coefficients=[[.8, .2], [.8, .2]])],
                       process_variance=[1e-6, 1e-6, 1e-6, 1e-4, 1e-3])
        changed = dict(library, models=[dict(efficiency=.2, coefficients=[[.1, .7], [.1, .7]]), library['models'][1]])
        a, b = SeparatedMotionFilter(library), SeparatedMotionFilter(changed)
        core = MotionStateFilter(library['process_variance'])
        path = Detour()
        navigators = [CapabilityNavigator(path) for _ in range(2)]
        controllers = [LocalModule('pi') for _ in range(2)]
        # Synthetic nominal envelope; this is an equivalence contract, not
        # physical navigation evidence or a new independent validation episode.
        capability = dict(forward_mps=.6, left_rps=.7, right_rps=.7, brake_mps2=3., delay_s=.1)
        command = np.zeros(2)
        for step in range(100):
            t = step*DT
            packet = dict(step=step-2, position=np.array([.4*(t-.04), 0.]),
                          yaw=np.array([.4 if step > 40 else 0., 0.]),
                          valid=np.ones(2, bool)) if step >= 2 and step % 2 == 0 else None
            gyro = .02 if step > 60 else 0.
            x = a.update(gyro, packet, command, step)
            y = b.update(gyro, packet, command, step)
            z = core.update(gyro, packet, step)
            if x is not None:
                for key in ('pose', 'twist', 'bias', 'weights'):
                    np.testing.assert_array_equal(x[key], y[key])
                    np.testing.assert_array_equal(x[key], z[key])
                outputs = [pi.update(nav.command(state['pose'], state['twist'], capability), state['twist'])
                           for state, nav, pi in zip((x, z), navigators, controllers)]
                np.testing.assert_array_equal(*outputs)
                command = outputs[0]
        self.assertFalse(np.allclose(x['probabilities'], y['probabilities']))
        self.assertFalse(hasattr(core, 'probabilities'))

    def test_zero_observed_risk_has_nonzero_interval(self):
        rows = [dict(task='fixed', method='m', seed=s, completed=True, safe_completed=True,
                     collision=False, safety_violation=False) for s in range(4)]
        result = episode_rate_intervals(rows)[0]
        self.assertEqual(result['independent_episodes'], 4)
        self.assertLess(result['wilson_95']['safe_completed'][0], .6)
        self.assertGreater(result['wilson_95']['collision'][1], .4)


if __name__ == '__main__': unittest.main()
