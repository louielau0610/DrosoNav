from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from channel_competition.flynav_core import FlyNavCore, FlyNavCoreConfig
from channel_competition.policy_runtime import export_policy, PolicyRuntime


def observation(x=0.42, y=-1.17, vx=0.05, vy=0.58):
    ego = torch.tensor([[1.6, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.08, 0.9, 0.9, 0.1, 0.9]])
    objects = torch.zeros(1, 8, 13)
    objects[0, 0] = torch.tensor(
        [x / 4, y / 4, vx / 1.2, vy / 1.2, 0.35, 0.02, 0.03, 1.0, 0.25, 0.25, 0.0, 1.0, 1.0]
    )
    return ego, objects


class FlyNavCoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.model = FlyNavCore()
        self.ego, self.objects = observation()

    def ablated(self, **options):
        model = FlyNavCore(replace(self.model.config, **options))
        model.load_state_dict(self.model.state_dict())
        return model

    def test_architecture_budget_and_recurrence(self):
        self.assertEqual(FlyNavCore.__mro__, (FlyNavCore, nn.Module, object))
        for n in (4, 8, 16):
            with self.subTest(units=n):
                model = FlyNavCore(FlyNavCoreConfig(units=n))
                state = model.initial(2)
                self.assertLess(model.budget()["deployment_parameters"], 2500)
                self.assertEqual(len(state), 6)
                self.assertEqual(state[0].shape, (2, 2, n))
                self.assertEqual(state[-1].shape, (2, 8, 3))

    def test_mirror_equivariance_of_actions_activity_and_state(self):
        ego = self.ego.clone()
        ego[:, [1, 2, 5, 7]] *= -1
        ego[:, [9, 10]] = ego[:, [10, 9]]
        objects = self.objects.clone()
        objects[..., [1, 3, 10]] *= -1
        a, b = self.model.initial(1), self.model.initial(1)
        for _ in range(5):
            u, _, a, left = self.model.policy(self.ego, self.objects, a, intent_noise=torch.tensor([[0.3]]))
            v, _, b, right = self.model.policy(ego, objects, b, intent_noise=torch.tensor([[-0.3]]))
            torch.testing.assert_close(u, v * v.new_tensor([1.0, -1.0]), atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(left["local_goal_population"], right["local_goal_population"].flip(-1))
            torch.testing.assert_close(a[2], b[2].flip(1))
            torch.testing.assert_close(a[3], -b[3], atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(a[-1], b[-1])

    def test_gradient_through_all_five_modules(self):
        state = self.model.initial(1)
        for _ in range(4):
            action, state, _ = self.model.step(self.ego, self.objects, state)
        action.sum().backward()
        for module in ("sensory", "directional", "goal", "motor", "track_yield"):
            with self.subTest(module=module):
                grads = [p.grad for p in getattr(self.model, module).parameters() if p.grad is not None]
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.0)

    def test_crossing_write_and_geometric_source(self):
        _, _, trace = self.model.step(self.ego, self.objects, self.model.initial(1))
        self.assertLess(trace["stopping_room_m"][0, 0], 0.0)
        self.assertGreater(trace["fast_pass_lateness_m"][0, 0], 0.0)
        self.assertGreater(trace["yield_trigger"][0, 0], 0.35)
        self.assertGreater(trace["upstream_withdrawal"][0], 0.25)
        for obj in (observation(-0.9, 0.0, 1.1, 0.0)[1], observation(-0.2, -0.25, 0.0, 0.65)[1]):
            _, _, trace = self.model.step(self.ego, obj, self.model.initial(1))
            self.assertEqual(trace["upstream_withdrawal"][0], 0.0)

    def test_ablation_switches_change_the_targeted_computation(self):
        _, state, normal = self.model.step(self.ego, self.objects, self.model.initial(1))
        _, _, veto = self.ablated(non_veto_yield_write=False).step(self.ego, self.objects, self.model.initial(1))
        self.assertGreater(normal["yield_trigger"][0, 0], veto["yield_trigger"][0, 0])
        _, _, disabled = self.ablated(source_aware_withdrawal=False).step(self.ego, self.objects, state)
        self.assertEqual(disabled["upstream_withdrawal"][0], 0.0)
        model = self.ablated(global_clamp_ablation=True)
        ego, rear = observation(-0.9, 0.0, 1.1, 0.0)
        _, _, clamp = model.step(ego, rear, model.initial(1))
        self.assertGreater(clamp["upstream_withdrawal"][0], 0.5)
        _, _, fixed = self.ablated(fixed_release_gate=0.24).step(self.ego, self.objects, state)
        torch.testing.assert_close(fixed["release_gate"], torch.full_like(fixed["release_gate"], 0.24))
        self.assertFalse(torch.allclose(fixed["release_gate"], normal["release_gate"]))
        _, _, unit = self.ablated(unit_population_ablation=True).step(self.ego, self.objects, self.model.initial(1))
        self.assertFalse(torch.allclose(unit["local_goal_population"], normal["local_goal_population"]))
        _, _, single = self.ablated(single_timescale_ablation=True).step(self.ego, self.objects, self.model.initial(1))
        self.assertNotAlmostEqual(single["motor_logits"][0, 1].item(), normal["motor_logits"][0, 1].item())
        slow = self.objects.clone()
        slow[..., 2:4] *= 0.05
        permute = torch.arange(7, -1, -1)
        _, retained, _ = self.model.step(self.ego, slow[:, permute], state)
        _, instant, _ = self.ablated(retain_yield_memory=False).step(self.ego, slow[:, permute], state)
        self.assertGreater(retained[-1][0, -1, 2], 0.0)
        self.assertEqual(instant[-1][0, -1, 2], 0.0)
        self.assertEqual(retained[-1][0, 0, 2], 0.0)

    def test_cpu_runtime_matches_recurrent_policy(self):
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            path = Path(folder) / "policy.onnx"
            export_policy(self.model, path)
            runtime = PolicyRuntime(path, self.model.recurrent_state_names)
            a, b = self.model.initial(1), self.model.initial(1)
            for dt in (0.10, 0.14, 0.10):
                noise = torch.tensor([[0.25]])
                latent, _, a, _ = self.model.policy(self.ego, self.objects, a, dt, False, intent_noise=noise)
                command, b, _ = runtime.step(self.ego, self.objects, b, dt, noise)
                torch.testing.assert_close(self.model.decode(latent), command, atol=2e-6, rtol=1e-5)
                for first, second in zip(a, b):
                    torch.testing.assert_close(first, second, atol=2e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
