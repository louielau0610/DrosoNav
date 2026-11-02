"""Focused common-domain and training checks for the new comparison."""
import unittest
import numpy as np
import torch
from .primitive_core import Config, Plant, decode
from .coordination_core import BASE, LocalCA, TrajectoryOracle, build, worlds, rollout, projected_allocation


class CoordinationTests(unittest.TestCase):
    def test_scripted_allocation_preserves_actions_and_gain_gradients(self):
        torch.manual_seed(9)
        matrix = torch.randn(3, 2, 12)
        offset, previous = torch.randn(3, 2), torch.rand(3, 12)
        desired = torch.randn(3, 2, requires_grad=True)
        action = previous
        lipschitz = matrix.square().sum((1, 2))+.0022
        for _ in range(12):
            residual = (matrix@action[..., None]).squeeze(-1)+offset-desired
            gradient = (matrix.transpose(1, 2)@residual[..., None]).squeeze(-1)
            gradient = gradient+.002*(action-previous)+.0002*action
            action = torch.clamp(action-gradient/lipschitz[:, None], 0., 1.)
        fast = projected_allocation(matrix, offset, desired, previous)
        torch.testing.assert_close(fast, action, rtol=1e-6, atol=1e-7)
        slow_grad = torch.autograd.grad(action.sum(), desired)[0]
        fast_grad = torch.autograd.grad(fast.sum(), desired)[0]
        torch.testing.assert_close(fast_grad, slow_grad, rtol=1e-6, atol=1e-7)

    def test_common_domain_and_exact_ca_reexpression(self):
        torch.manual_seed(1)
        a = torch.rand(5, 6, 2)
        phase = torch.rand(5, 6)*2-1
        center = -BASE*a[..., 0]
        amplitude = BASE+center+.04*a[..., 1]
        torch.testing.assert_close(decode(BASE, a[..., 0], a[..., 1], phase, Config()),
                                   center+amplitude*phase, rtol=1e-6, atol=1e-8)
        for kind in ("roles", "generic"):
            model = build(kind)
            self.assertFalse(model.base_logit.requires_grad)
            self.assertEqual(float(model.base_logit), 0.)

    def test_crossed_tasks_and_finite_gradients(self):
        torch.set_num_threads(1)
        w = worlds(225001)
        self.assertEqual(len(set((a, v, t) for a, v, t in w["tasks"])), 45)
        # Short prefix is sufficient to check all new gradient paths, not performance.
        for key in ("target", "speed", "available", "noise"):
            w[key] = w[key][:10]
        for kind in ("roles", "generic", "ca", "central", "allocation"):
            model = build(kind, 4)
            score, _ = rollout(model, w, backward=True, chunk=5)
            self.assertTrue(np.isfinite(score))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters() if p.requires_grad))
            model.reset(len(w["ids"]))
            output = model(Plant(w, Config()).observe(0))
            self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
