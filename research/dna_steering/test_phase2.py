"""Phase 2 checks: torch/numpy parity, structural constraints and causality."""
import unittest
import numpy as np
import torch
from .envs import Config, scenarios
from .controllers import Controller, INITIAL
from .evaluate import rollout, rollout_policy
from . import torch_models as tm


class Phase2Tests(unittest.TestCase):
    def setUp(self):
        self.c = Config(duration=2.0)
        self.w = scenarios(seed=4100, per_family=2, config=self.c)
        self.bio_init = dict(tau_fast=0.04, gap=0.18, gain_slow=3.0,
                             extra=4.0, damping=0.8, competition=0.35)
        self.bio_params = [4.0, 3.0, 0.8, 0.04, 0.18, 0.35]

    def test_torch_bio_matches_numpy_controller(self):
        expected = rollout("bio", self.bio_params, self.w, self.c)
        model = tm.TorchBio(self.bio_init, dt=self.c.dt)
        actual = rollout_policy(tm.TorchAdapter(model, len(self.w["ids"])), self.w, self.c)
        for key in ["command", "executed", "theta", "omega", "error"]:
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-5, rtol=0)

    def test_torch_plant_matches_numpy_plant(self):
        expected = rollout("bio", self.bio_params, self.w, self.c)
        model = tm.TorchBio(self.bio_init, dt=self.c.dt)
        actual = tm.rollout(model, tm.TorchWorlds(self.w, self.c), self.c)
        for key in ["command", "executed", "theta", "omega", "error"]:
            np.testing.assert_allclose(actual[key].detach().numpy(), expected[key],
                                       atol=1e-5, rtol=0)

    def test_structural_constraints(self):
        model = tm.TorchBio(self.bio_init, dt=self.c.dt)
        for raw in (torch.full((6,), -20.0), torch.full((6,), 20.0)):
            with torch.no_grad():
                model.raw.copy_(raw)
            report = model.parameters_for_report()
            self.assertGreaterEqual(report["gain_fast"], report["gain_slow"])
            self.assertGreater(report["tau_slow"], report["tau_fast"])

    def test_future_target_and_disturbance_are_invisible(self):
        changed = {k: (v.copy() if isinstance(v, np.ndarray) else v)
                   for k, v in self.w.items()}
        changed["target"][40:] = changed["target"][40:]+1.0
        changed["disturbance"][40:] = changed["disturbance"][40:]+2.0
        worlds = tm.TorchWorlds(self.w, self.c)
        changed_worlds = tm.TorchWorlds(changed, self.c)
        for kind in ["mlp", "gru"]:
            model = tm.build_model(kind, seed=7, dt=self.c.dt)
            first = tm.rollout(model, worlds, self.c)
            second = tm.rollout(model, changed_worlds, self.c)
            np.testing.assert_allclose(first["command"][:40].detach().numpy(),
                                       second["command"][:40].detach().numpy(),
                                       atol=1e-6, rtol=0)

    def test_torch_adapter_matches_torch_rollout(self):
        model = tm.build_model("gru", seed=9, dt=self.c.dt)
        expected = tm.rollout(model, tm.TorchWorlds(self.w, self.c), self.c)
        actual = rollout_policy(tm.TorchAdapter(model, len(self.w["ids"])), self.w, self.c)
        np.testing.assert_allclose(actual["command"], expected["command"].detach().numpy(),
                                   atol=1e-5, rtol=0)

    def test_trainable_models_receive_finite_gradients(self):
        worlds = tm.TorchWorlds(self.w, self.c)
        for kind in ["bio", "mlp", "gru"]:
            model = tm.build_model(kind, init=self.bio_init if kind == "bio" else None,
                                   seed=11, dt=self.c.dt)
            loss = tm.phase2_loss(tm.rollout(model, worlds, self.c), worlds, self.c)
            loss.backward()
            self.assertTrue(np.isfinite(float(loss.detach())))
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))

    def test_classical_phase2_signs(self):
        for kind in ["leadlag", "lqr"]:
            policy = Controller(kind, INITIAL[kind], 2, self.c)
            e = np.array([0.5, -0.5])
            command = policy.act(np.column_stack([np.sin(e), np.cos(e),
                                                  np.zeros((2, 3))]))
            self.assertGreater(command[0], 0)
            self.assertLess(command[1], 0)


if __name__ == "__main__":
    unittest.main()
