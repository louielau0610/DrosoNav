"""Necessary equivalence checks for vectorized independent-seed training."""
import unittest
import numpy as np
import torch
from .primitive_core import Plant, Config
from .replication_core import FastPlant, SeedPolicy, training_worlds, subset, repeat_worlds, rollout, METHODS


class ReplicationTests(unittest.TestCase):
    def test_full_state_reference_is_memoryless_with_proprioceptive_access(self):
        w = subset(training_worlds(246003), [0, 2])
        model = SeedPolicy("functional_state", [9])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 161)
        g, local = Plant(w, Config()).observe(0)
        local = local.clone().requires_grad_()
        model.reset(2)
        first = model((g, local))
        model.state[:] = .8
        second = model((g, local))
        torch.testing.assert_close(first, second, rtol=0., atol=0.)
        gradient = torch.autograd.grad(second.sum(), local)[0]
        self.assertGreater(float(gradient[..., 0].abs().sum()), 0.)

    def test_scripted_physics_preserves_trajectory_and_action_gradients(self):
        torch.set_num_threads(1)
        w = subset(training_worlds(246001), [0, 4, 9])
        slow, fast = Plant(w, Config()), FastPlant(w, Config())
        commands = torch.randn(10, 3, 6)*.03
        a = commands.clone().requires_grad_()
        b = commands.clone().requires_grad_()
        for i in range(10):
            slow.step(a[i], i); fast.step(b[i], i)
        torch.testing.assert_close(slow.body, fast.body, rtol=1e-5, atol=1e-7)
        ga = torch.autograd.grad(slow.body.square().sum(), a)[0]
        gb = torch.autograd.grad(fast.body.square().sum(), b)[0]
        torch.testing.assert_close(ga, gb, rtol=2e-5, atol=2e-6)

    def test_seed_gradients_and_clipping_are_independent(self):
        torch.set_num_threads(1)
        w = subset(training_worlds(246002), [0, 6])
        for key in ("target", "speed", "available", "noise"):
            w[key] = w[key][:12]
        for kind in METHODS:
            batched = SeedPolicy(kind, [7, 8])
            loss, _ = rollout(batched, repeat_worlds(w, 2), backward=True, chunk=6)
            batched.clip_gradients()
            for j, seed in enumerate([7, 8]):
                serial = SeedPolicy(kind, [seed])
                score, _ = rollout(serial, w, backward=True, chunk=6)
                serial.clip_gradients()
                np.testing.assert_allclose(loss[j], score[0], rtol=1e-5, atol=1e-6)
                for left, right in zip(batched.parameters(), serial.parameters()):
                    torch.testing.assert_close(left.grad[j], right.grad[0], rtol=3e-5, atol=3e-6)


if __name__ == "__main__":
    unittest.main()
