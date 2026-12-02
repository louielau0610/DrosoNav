from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from drosonav import DrosoNav, PUBLISHED_SEEDS, load_policy
from drosonav.surrogate import initial_plant, pack_worlds, remaining_distance, sense
from drosonav.scenarios import curriculum_batch, heldout_suite, wall
from drosonav.runtime import export_policy, PolicyRuntime


def observation(x=0.42, y=-1.17, vx=0.05, vy=0.58):
    ego = torch.tensor([[1.6, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.08, 0.9, 0.9, 0.1, 0.9]])
    objects = torch.zeros(1, 8, 13)
    objects[0, 0] = torch.tensor(
        [x / 4, y / 4, vx / 1.2, vy / 1.2, 0.35, 0.02, 0.03, 1.0, 0.25, 0.25, 0.0, 1.0, 1.0]
    )
    return ego, objects


class DrosoNavTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.model = DrosoNav()
        self.ego, self.objects = observation()

    def test_published_checkpoints(self):
        for seed in PUBLISHED_SEEDS:
            with self.subTest(seed=seed):
                model = load_policy(seed)
                self.assertEqual(model.budget()["deployment_parameters"], 912)
                state = model.initial(1)
                self.assertEqual(sum(x.numel() for x in state), 81)
                command, state, _ = model.step(self.ego, self.objects, state)
                self.assertTrue(torch.isfinite(command).all())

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

    def test_obstacles_reach_critic(self):
        state = self.model.initial(1)
        _, v, _, _ = self.model.policy(self.ego, self.objects, state)
        _, empty, _, _ = self.model.policy(self.ego, self.objects*0, state)
        self.assertGreater((v-empty).abs().item(), 1e-5)

    def test_geodesic_is_reward_only_and_detours(self):
        spec = dict(pattern="wall", start=[0,0,0], goal=[4,0,0], limits=[-1,5,-2.5,2.5],
                    objects=[wall("wall", 1.8, 0, 0.2, 1.0)])
        world = pack_worlds([spec], np.random.default_rng(5), 8, "cpu", randomized=False)
        plant = initial_plant(world)
        a = remaining_distance(world, torch.tensor([[1.,0.,0.]]))
        b = remaining_distance(world, torch.tensor([[1.,0.9,0.]]))
        self.assertLess(b.item(), a.item())
        noise = torch.zeros(1, 11, 9)
        for p, q in zip(sense(world, plant, noise), sense(world._replace(geodesic=world.geodesic*0), plant, noise)):
            torch.testing.assert_close(p, q)

    def test_collision_keeps_remaining_potential(self):
        from drosonav.surrogate import advance, REWARD
        spec = dict(pattern="wall", start=[0, 0, 0], goal=[8, 0, 0], limits=[-2, 10, -3, 3],
                    objects=[wall("block", 1.2, 0, 0.2, 0.6)])
        world = pack_worlds([spec], np.random.default_rng(1), 8, "cpu", randomized=False)
        plant = initial_plant(world)._replace(pose=torch.tensor([[0.65, 0., 0.]]))
        def tick(w):
            return advance(w, plant, torch.zeros(1, 2), plant.tracks, plant.age)
        nxt, reward, done, success, contact, *_ = tick(world)
        self.assertTrue(done.item() and contact.item() and not success.item())
        self.assertLess(reward.item(), 0)
        unshaped = tick(world._replace(geodesic=torch.zeros_like(world.geodesic)))[1]
        expected = REWARD["geodesic"] * (remaining_distance(world, plant.pose) - 0.99*remaining_distance(world, nxt.pose))
        torch.testing.assert_close(reward-unshaped, expected)
        self.assertLess((reward-unshaped).item(), 0.5)

    def test_local_corridor_matches_wrapped_neighborhood_reference(self):
        d = self.model.directional
        t = torch.linspace(-2, 2, 64)[None]
        cross = (t.sin()*2).requires_grad_()
        section = torch.sigmoid(3*t)
        actual = d.local_section_distance(t, cross, section)
        reference = torch.stack([(t-cross.roll(i, -1)).abs() + 5*(1-section.roll(i, -1))
                                 for i in range(-4, 5)]).amin(0)
        torch.testing.assert_close(actual, reference)
        actual.sum().backward()
        self.assertGreater(cross.grad.abs().sum().item(), 0)
        self.assertEqual(d.section_neighbors.shape, (64, 9))

    def test_warmup_empty_goal_and_idle_cost(self):
        from drosonav.surrogate import advance
        cases, rng = curriculum_batch(101, 0, 1, 64)
        empty = [s for s in cases if s["pattern"] == "empty"]
        self.assertEqual(len(empty), 16)
        world = pack_worlds(empty[:1], rng, 256, "cpu", randomized=False, potential_horizon_m=3)
        plant = initial_plant(world)
        move = lambda p: advance(world, p, torch.zeros(1, 2), p.tracks, p.age)
        self.assertFalse(move(plant)[3].item())
        self.assertLess(move(plant)[1].item(), 0)
        self.assertTrue(move(plant._replace(pose=world.goal))[3].item())

    def test_layout_distributions(self):
        cases = heldout_suite()
        static = [c["spec"]["pattern"] for c in cases if c["family"] == "static_clutter"]
        self.assertEqual(static.count("shifted_apertures"), 10)
        self.assertEqual(static.count("staggered"), 10)
        for case in cases:
            if case["spec"]["pattern"] == "rear":
                obj = case["spec"]["objects"][0]
                self.assertTrue(-0.96 <= obj["center"][0] <= -0.78)
                self.assertLessEqual(abs(obj["center"][1]), 0.14)
                _, delay, end, stop = obj["motion"]["times"]
                self.assertTrue(0.20 <= delay <= 0.40)
                self.assertTrue(1.05 <= obj["motion"]["offsets"][2][0]/(end-delay) <= 1.30)
                self.assertAlmostEqual(stop-end, 0.30)
        cases, _ = curriculum_batch(101, 1, 3, 96)
        static = [c["pattern"] for c in cases if c["family"] == "static_clutter"]
        self.assertLessEqual(abs(static.count("narrow_gaps") - 0.4*len(static)), 0.51)

    def test_proxy_oblique_completion_agrees_with_legged_task_direction(self):
        from drosonav.platform.go2.completion import obstacle_region_cleared
        from drosonav.surrogate import advance
        case = dict(start=[0, 0, 0], goal=[3, 3, 0], limits=[-3, 6, -3, 6],
                    objects=[wall("w", 2, 2, .2, .2)], pattern="staggered")
        w = pack_worlds([case], np.random.default_rng(3), 3, "cpu", randomized=False, route_axis=True)
        self.assertTrue(w.starts_uncleared.item())
        for xy in ([3.1, .4], [3.1, 3.1]):
            plant = initial_plant(w)._replace(pose=torch.tensor([[*xy, 0.0]]))
            nxt, _, _, safe, _, _, _ = advance(w, plant, torch.zeros(1, 2), plant.tracks, plant.age)
            boxes = w.actors[:, 1]
            target = obstacle_region_cleared(nxt.pose, w.start, w.goal, boxes[..., :2], boxes[..., 8:10],
                                             boxes[..., 10], boxes[..., :2], boxes[..., 7]>0)
            self.assertEqual(safe.item(), target.item())
        self.assertTrue(safe.item())

    def test_recurrent_ppo_replays_conditional_log_density_across_resets(self):
        from drosonav.train import log_prob, reset_episode, rollout_noise, select
        sensor, exploration = rollout_noise(6, 1, "cpu", 11)
        cases, rng = curriculum_batch(101, 1, 2, 1)
        world = pack_worlds(cases, rng, 6, "cpu", randomized=False)
        plant = initial_plant(world)
        initial = state = self.model.initial(1)
        history = []
        with torch.no_grad():
            for i in range(6):
                ego, objects, _, _ = sense(world, plant, sensor[i])
                mean, _, state, _ = self.model.policy(ego, objects, state, intent_noise=exploration[i, :, :1])
                latent = mean + self.model.log_std.exp() * exploration[i, :, 1:3]
                old = log_prob(latent, mean, self.model.log_std)
                done = torch.tensor([i == 2])
                history.append((ego, objects, latent, old, done))
                plant, state = reset_episode(plant, state, done, initial_plant(world), initial)
            state = initial
            for i, (ego, objects, action, old, done) in enumerate(history):
                mean, _, state, _ = self.model.policy(ego, objects, state, intent_noise=exploration[i, :, :1])
                new = log_prob(action, mean, self.model.log_std)
                torch.testing.assert_close((new-old).exp(), torch.ones_like(old))
                state = tuple(select(a, done, b) for a, b in zip(state, initial))

    def test_cpu_runtime_matches_recurrent_policy(self):
        from importlib.util import find_spec
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            path = Path(folder) / "policy.onnx"
            export_policy(self.model, path)
            runtime = PolicyRuntime(path, self.model.recurrent_state_names)
            a, b = self.model.initial(1), self.model.initial(1)
            compiled = PolicyRuntime(path, self.model.recurrent_state_names, "openvino") if find_spec("openvino") else None
            c = self.model.initial(1)
            for dt in (0.10, 0.14, 0.10):
                noise = torch.tensor([[0.25]])
                latent, _, a, _ = self.model.policy(self.ego, self.objects, a, dt, False, intent_noise=noise)
                command, b, _ = runtime.step(self.ego, self.objects, b, dt, noise)
                torch.testing.assert_close(self.model.decode(latent), command, atol=2e-6, rtol=1e-5)
                for first, second in zip(a, b):
                    torch.testing.assert_close(first, second, atol=2e-6, rtol=1e-5)
                if compiled:
                    prior = tuple(x.clone() for x in c)
                    actual, updated, _ = compiled.step(self.ego, self.objects, c, dt, noise)
                    torch.testing.assert_close(actual, command, atol=2e-4, rtol=1e-4)
                    for before, after, ref, result in zip(prior, c, b, updated):
                        torch.testing.assert_close(before, after)
                        torch.testing.assert_close(ref, result, atol=2e-4, rtol=1e-4)
                    c = updated

    def test_resume_accepts_only_extension_of_same_physical_protocol(self):
        from drosonav.evaluate import compatible_extension
        previous = dict(suite="heldout100", cases=["a"], models="final",
                        onnx_backend="openvino", protocol_round=3, layout_seed=10, controllers=["a","b"])
        requested = dict(previous, controllers=["a","b","c"])
        self.assertTrue(compatible_extension(previous, requested))
        self.assertFalse(compatible_extension(previous, dict(requested, controllers=["a","c"])))
        self.assertFalse(compatible_extension(previous, dict(requested, layout_seed=11)))
        requested.pop("onnx_backend")
        self.assertFalse(compatible_extension(previous, requested))


if __name__ == "__main__":
    unittest.main()
