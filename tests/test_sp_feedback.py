"""Causal inputs, correct references, selective gating and applied S/P bounds."""
import unittest
import numpy as np

from active_disturbance.sp_feedback import EncoderStream, FeedbackParameters, SelectiveFeedback
from active_disturbance.sp_experiment import Task, push_force, reference
from common.sp.control import Go2Plant


class SPFeedbackTests(unittest.TestCase):
    def test_encoder_delay_is_causal_and_predicts_from_past_only(self):
        stream = EncoderStream(1, q_std=0., dq_std=0.)
        q = np.ones((4, 3))
        stream.sample(q, 2*q)
        predicted, velocity = stream.sample(100*q, 200*q)
        np.testing.assert_allclose(predicted, 1.02*q)
        np.testing.assert_array_equal(velocity, 2*q)

    def test_correct_moving_reference_has_no_added_reflex(self):
        q = np.ones((4, 3)); dq = 3*q; a = np.full((4, 2), .4)
        for method in SelectiveFeedback.methods:
            module = SelectiveFeedback(method)
            module.observe(q, dq)
            applied = module.correct(a, q, dq, q, np.linspace(-1, 1, 4), 1.5)
            np.testing.assert_array_equal(applied, a)

    def test_selective_gate_preserves_position_branch(self):
        q = np.zeros((4, 3)); ones = np.ones((4, 3)); a = np.full((4, 2), .5)
        fixed, gate = SelectiveFeedback('fixed'), SelectiveFeedback('dynamic')
        for module in (fixed, gate):
            module.observe(q, q)
            module.correct(a, .01*ones, 3*ones, ones, np.zeros(4), 1.5)
        np.testing.assert_array_equal(fixed.last['position_branch'], gate.last['position_branch'])
        self.assertTrue((gate.last['gate'] < 1.).all())
        self.assertTrue((np.abs(gate.last['shift']) < np.abs(fixed.last['shift'])).all())

    def test_zero_strength_matches_fixed_and_bounds_hold(self):
        a = np.full((4, 2), .5); ones = np.ones((4, 3))
        modules = [SelectiveFeedback('fixed'), SelectiveFeedback('dynamic', FeedbackParameters(strength=0.))]
        output = []
        for module in modules:
            module.observe(-100*ones, -100*ones)
            output.append(module.correct(a, ones, ones, ones, np.array([-1., 0., .5, 1.]), 1.5))
        np.testing.assert_array_equal(*output)
        self.assertLessEqual(np.abs(output[0]-a).max(), .15+1e-12)

    def test_zero_feedback_preserves_existing_low_level(self):
        base, wrapped = Go2Plant(), Go2Plant()
        base.reset(); wrapped.reset()
        module = SelectiveFeedback('dynamic', FeedbackParameters(position_gain=0., movement_gain=0.))
        activity = np.tile([.7, .1], (4, 1))
        for t in (0., .01, .02):
            module.observe(wrapped.data.qpos[wrapped.qadr], wrapped.data.qvel[wrapped.vadr])
            first = base.low_level(activity, t)[0]
            second = wrapped.low_level(activity, t, feedback=module)[0]
            np.testing.assert_array_equal(first, second)
            base.step(first); wrapped.step(second)

    def test_four_condition_factors_and_force_release(self):
        task = Task()
        self.assertEqual(reference(0., 1, task), reference(0., 0, task))
        self.assertGreater(reference(3., 1, task), reference(3., 0, task))
        self.assertEqual(push_force(task.push_start, 0, task), 0.)
        self.assertEqual(push_force(task.push_start, 1, task), task.push_force)
        self.assertEqual(push_force(task.push_start+task.push_duration, 1, task), 0.)
        times = np.arange(round((task.settle+task.duration)/.002))*.002-task.settle
        self.assertEqual(sum(push_force(t, 1, task) != 0. for t in times), 90)


if __name__ == '__main__':
    unittest.main()
