"""Checks for changed semantics: interface equivalence and matched independent fits."""
import unittest
import numpy as np
import torch
from .replication_core import SeedPolicy, subset, repeat_worlds, rollout as previous_rollout
from .stability_core import InterfacePolicy, pool, rollout


class StabilityTests(unittest.TestCase):
    def test_six_leg_interface_preserves_existing_outputs_and_gradients(self):
        torch.set_num_threads(1)
        w = subset(pool(346901), [1, 7])
        for key in ("target", "speed", "available", "noise"):
            w[key] = w[key][:18]
        for kind in ("roles", "generic", "functional_state", "generic_state", "ca", "no_local"):
            left, right = SeedPolicy(kind, [31]), InterfacePolicy(kind, [31])
            a, ta = previous_rollout(left, w, backward=True, collect=True, chunk=9)
            b, tb = rollout(right, w, backward=True, collect=True, chunk=9)
            np.testing.assert_allclose(a, b, rtol=1e-6)
            np.testing.assert_allclose(ta["body"], tb["body"], atol=1e-7)
            for p, q in zip(left.parameters(), right.parameters()):
                torch.testing.assert_close(p.grad, q.grad)

    def test_full_state_memory_and_four_leg_seed_independence(self):
        torch.set_num_threads(1)
        w = subset(pool(346902, covered=True, legs=4), [0, 4])
        for key in ("target", "speed", "available", "noise"):
            w[key] = w[key][:15]
        for kind in ("functional_memory", "generic_memory", "roles", "ca"):
            batch = InterfacePolicy(kind, [41, 42], 4)
            score, trace = rollout(batch, repeat_worlds(w, 2), backward=True, collect=True, chunk=5)
            batch.clip_gradients()
            self.assertEqual(trace["activity"].shape, (15, 4, 4, 2))
            for j, seed in enumerate((41, 42)):
                single = InterfacePolicy(kind, [seed], 4)
                one, _ = rollout(single, w, backward=True, chunk=5)
                single.clip_gradients()
                np.testing.assert_allclose(score[j], one[0], rtol=1e-5)
                for p, q in zip(batch.parameters(), single.parameters()):
                    torch.testing.assert_close(p.grad[j], q.grad[0], rtol=3e-5, atol=3e-6)


if __name__ == "__main__":
    unittest.main()
