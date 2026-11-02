"""Focused tests for mechanical direction, passive contact, and neural ownership."""
import unittest
import numpy as np
import torch
from .primitive_core import Config, Plant, build, decode, make_worlds, rollout


class PrimitiveTests(unittest.TestCase):
    def test_gesture_endpoints_and_phase_reversal(self):
        c = Config()
        b, s, p = torch.tensor(.04), torch.tensor(.3), torch.tensor(.2)
        front = decode(b, s, p, torch.tensor(1.), c)
        back = decode(b, s, p, torch.tensor(-1.), c)
        self.assertAlmostEqual(float(front), .04*(1-.6)+.04*.2, places=7)
        self.assertAlmostEqual(float(back), -.04-.04*.2, places=7)
        # Changing P moves opposite endpoints in opposite directions, while S
        # leaves the posterior endpoint unchanged. This is not a scalar yaw gain.
        self.assertEqual(float(decode(b, s+.1, p, torch.tensor(-1.), c)-back), 0.)

    def test_contact_is_passive_and_turn_has_correct_sign(self):
        torch.set_num_threads(1)
        c = Config(duration=2.)
        w = make_worlds(71, per_family=1, config=c)
        for key in ("mass", "inertia", "friction", "stiffness", "motor_tau", "frequency", "phase0"):
            w[key][:] = w[key].mean()
        plant = Plant(w, c)
        for i in range(len(w["target"])):
            phase, _ = plant.geometry(i)
            amplitudes = torch.tensor([.02, .02, .02, .05, .05, .05])
            mechanical = plant.step(amplitudes*phase.cos(), i)
            self.assertTrue(torch.all(mechanical["slip_power"] >= -1e-7))
        self.assertGreater(float(plant.body[:, 3].mean()), 0.)
        self.assertGreater(float(plant.body[:, 2].mean()), 0.)

    def test_no_neural_output_means_no_task_control(self):
        c = Config(duration=.5)
        w = make_worlds(72, 1, config=c)
        model = build("recruit", config=c)
        model.intervention = "zero_neural"
        with torch.no_grad():
            _, records = rollout(model, w, c, collect=True)
        np.testing.assert_array_equal(records["body"], 0.)
        np.testing.assert_array_equal(records["action"], 0.)

    def test_trainable_policies_have_finite_causal_gradients(self):
        c = Config(duration=.3)
        w = make_worlds(73, 1, config=c)
        for kind in ["recruit", "generic_local", "central", "fixed_mix", "no_local_feedback", "memoryless", "no_short", "no_extend", "classical"]:
            model = build(kind, config=c)
            loss, _ = rollout(model, w, c, backward=True, chunk=5)
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_memoryless_readout_does_not_depend_on_previous_recruitment(self):
        c = Config(duration=.1)
        obs = Plant(make_worlds(74, 1, config=c), c).observe(0)
        a, b = build("memoryless", 10, c), build("memoryless", 10, c)
        a.reset(4); b.reset(4)
        b.state[:] = .8
        torch.testing.assert_close(a(obs), b(obs), rtol=0., atol=1e-8)

    def test_static_baseline_has_no_task_bypass_and_is_trainable(self):
        c = Config(duration=.3)
        w = make_worlds(75, 1, config=c)
        obs = Plant(w, c).observe(0)
        for kind in ("roles_only", "generic_roles"):
            model = build(kind, 11, c)
            self.assertIsNone(model.common)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 170)
            model.intervention = "neutral_primitives"
            model.reset(4)
            a = model(obs)
            changed = obs[0].clone()
            changed[:, [0, 4, 5, 6]] += 1.
            b = model((changed, obs[1]))
            torch.testing.assert_close(a, b, rtol=0., atol=0.)
            model.intervention = None
            loss, _ = rollout(model, w, c, backward=True, chunk=5)
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
