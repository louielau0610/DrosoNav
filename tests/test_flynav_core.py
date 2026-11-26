from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from channel_competition.flynav_core import FlyNavCore, FlyNavCoreConfig, load_core
from channel_competition.gru_navigation import BodyAwareGRUNetwork
from channel_competition.paper_proxy import initial_plant, pack_worlds, remaining_distance, sense
from channel_competition.paper_worlds import curriculum_batch, heldout_suite, wall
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

    def test_published_mainline_layout(self):
        package = Path(__file__).resolve().parents[1] / "channel_competition"
        weights = package / "models/flynav_core"
        core, _ = load_core(weights / "flynav_core_s101.pt")
        self.assertEqual(type(core).__mro__, (FlyNavCore, nn.Module, object))
        self.assertEqual(len(core.initial(1)), 6)
        self.assertEqual(core.budget()["deployment_parameters"], 905)
        evidence = package / "evidence/flynav_core"
        for name, key in (("table1_main", "methods"), ("table2_ablations", "methods"),
                          ("table3_go2w_pure_neural", "episodes"), ("learning_curves", "rows")):
            with self.subTest(name=name):
                self.assertTrue(json.loads((evidence / f"{name}.json").read_text(encoding="utf-8"))[key])
        for obsolete in (weights / "paper_v2_screening", weights / "paper_v3",
                         package / "evidence/paper_v1"):
            self.assertFalse(obsolete.exists(), str(obsolete))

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

    def test_p0_default_and_directional_interventions(self):
        explicit = self.ablated(mask_only_yield_ablation=False, undirected_yield_trigger=False,
                                m2_single_scale_ablation=False, m2_no_aperture_corridor_ablation=False)
        baseline = self.model.step(self.ego, self.objects, self.model.initial(1))
        command, state, trace = explicit.step(self.ego, self.objects, explicit.initial(1))
        for a, b in [(command, baseline[0]), *zip(state, baseline[1]),
                     *((trace[k], v) for k, v in baseline[2].items() if torch.is_tensor(v))]:
            self.assertTrue(torch.equal(a, b))
        for option in ("m2_single_scale_ablation", "m2_no_aperture_corridor_ablation"):
            model = self.ablated(**{option: True})
            _, _, changed = model.step(self.ego, self.objects, model.initial(1))
            self.assertFalse(torch.equal(changed["local_goal_population"], trace["local_goal_population"]))
            self.assertTrue(torch.equal(changed["yield_trigger"], trace["yield_trigger"]))

    def test_p0_m5_read_mask_and_unsigned_writer(self):
        ego, rear = observation(-0.75, 0.03, 1.18, 0.0)
        mask = self.ablated(mask_only_yield_ablation=True)
        unsigned = self.ablated(mask_only_yield_ablation=True, undirected_yield_trigger=True)
        for objects in (rear, self.objects):
            senses = self.model.sensory(ego, objects)
            keys = objects[..., 12]
            memory = self.model.initial(1)[-1]
            memory[0, 0, 2] = 0.8
            args = (ego, objects, senses, senses["geometry"], keys, memory, torch.ones(1), 0.1)
            _, brake, _, original = self.model.track_yield(*args)
            _, comparison_brake, _, read = mask.track_yield(*args)
            self.assertTrue(torch.equal(brake, comparison_brake))
            for name in ("yield_memory", "yield_trigger", "stopping_room_m", "fast_pass_lateness_m"):
                self.assertTrue(torch.equal(original[name], read[name]))
            self.assertTrue(torch.equal(read["upstream_withdrawal_by_track"], read["yield_memory"] * senses["moving"]))
            if objects is rear:
                _, _, _, write = unsigned.track_yield(*args)
                self.assertEqual(float(read["yield_trigger"][0, 0]), 0.0)
                self.assertGreater(float(write["yield_trigger"][0, 0]), 0.0)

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
        self.assertEqual(unit["population_covariance"].abs().max().item(), 0)
        self.assertEqual(unit["local_goal_population"].count_nonzero().item(), 1)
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

    def test_causal_aperture_and_intent_release(self):
        ego, boxes = observation()
        boxes.zero_()
        for i, y in enumerate((-1.0, 2.0)):
            boxes[0, i] = torch.tensor([0.60, y/4, 0, 0, 1, 0, 0.03, 1, 0.17, 1, 0, 1, i+1])
        state = self.model.initial(1)
        _, _, _, activity = self.model.policy(ego, boxes, state)
        aperture = activity["aperture"][0]
        self.assertGreater(aperture[34:37].max(), aperture[29:32].max())
        senses = self.model.sensory(ego, boxes)
        body = senses["body"]
        softplus = torch.nn.functional.softplus
        surface = body[:, 4] * torch.exp(-5*body[:, 0] / softplus(self.model.directional.raw_range))
        broad = ((self.model.directional.similarity-1) / softplus(self.model.directional.raw_spread).square()).softmax(-1)
        broad_hazard = (surface + 0.5*senses["forecast"]) @ broad.T
        self.assertLess(activity["sharp_hazard"][0, 34], broad_hazard[0, 34])
        self.assertIn(activity["local_goal_population"].argmax().item(), (33, 34, 35))
        prior = (*state[:3], torch.ones_like(state[3]), *state[4:])
        for _ in range(5):
            _, _, prior, _ = self.model.policy(ego, boxes*0, prior)
        self.assertLess(abs(prior[3].item()), 0.025)

    def test_obstacles_reach_both_critics(self):
        for model in (self.model, BodyAwareGRUNetwork()):
            state = model.initial(1)
            _, v, _, _ = model.policy(self.ego, self.objects, state)
            _, empty, _, _ = model.policy(self.ego, self.objects*0, state)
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
        from channel_competition.paper_proxy import advance, REWARD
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
        from channel_competition.paper_proxy import advance
        cases, rng = curriculum_batch(101, 0, 1, 64)
        empty = [s for s in cases if s["pattern"] == "empty"]
        self.assertEqual(len(empty), 16)
        world = pack_worlds(empty[:1], rng, 256, "cpu", randomized=False, potential_horizon_m=3)
        plant = initial_plant(world)
        move = lambda p: advance(world, p, torch.zeros(1, 2), p.tracks, p.age)
        self.assertFalse(move(plant)[3].item())
        self.assertLess(move(plant)[1].item(), 0)
        self.assertTrue(move(plant._replace(pose=world.goal))[3].item())

    def test_wheel_partial_scan_recomputes_radius_and_preserves_reward_geometry(self):
        from channel_competition.paper_proxy import wheel_contours
        spec = dict(pattern="short_exit", region_task=True, start=[0,0,0], goal=[4,0,0],
                    limits=[-1,5,-2,2], objects=[wall("a",2,0,.4,.3)])
        world = pack_worlds([spec]*4, np.random.default_rng(7), 4, "cpu", randomized=False)
        true = world.actors[:, 0]
        _, partial = wheel_contours(world, initial_plant(world), true)
        torch.testing.assert_close(partial[0], true[0])
        self.assertLess(partial[3,0,8], true[3,0,8])
        torch.testing.assert_close(partial[3,0,4], partial[3,0,8:10].norm())
        torch.testing.assert_close(partial[3,0,0]-partial[3,0,8], true[3,0,0]-true[3,0,8])
        self.assertAlmostEqual(true[3,0,8].item(), 0.4)

    def test_wheel_pose_distance_is_periodic_and_reward_only(self):
        spec = dict(pattern="short_exit", region_task=True, start=[0, 0, 0], goal=[4, 0, 0],
                    limits=[-1, 5, -2, 2], objects=[wall("a", 2, 0, .4, .3)])
        world = pack_worlds([spec], np.random.default_rng(7), 4, "cpu", randomized=False, heading_potential=True)
        plant = initial_plant(world)
        distance = remaining_distance(world, plant.pose)
        torch.testing.assert_close(distance, remaining_distance(world, plant.pose + torch.tensor([0., 0., 2*np.pi])))
        self.assertGreater(distance.item(), 2.0)
        self.assertLess(remaining_distance(world, world.goal).item(), .01)
        noise = torch.zeros(1, 11, 9)
        other = world._replace(wheel_distance=torch.zeros_like(world.wheel_distance))
        for a, b in zip(sense(world, plant, noise), sense(other, plant, noise)):
            torch.testing.assert_close(a, b)

    def test_complete_wheel_packets_match_the_noiseless_observation_condition(self):
        from channel_competition.paper_worlds import egress_batch
        specs, rng = egress_batch(101, 30001, 24, wide_wheel_domain=True)
        self.assertEqual(sum(s["complete_packet"] for s in specs), 8)
        self.assertGreater(max(abs(b["yaw"]) for s in specs for b in s["objects"]), 1.4)
        world = pack_worlds(specs[:3], rng, 4, "cpu", randomized=False)
        plant = initial_plant(world)
        a = sense(world, plant, torch.zeros(3, 11, 9), partial_wheel=True)
        b = sense(world, plant, torch.full((3, 11, 9), -2.), partial_wheel=True)
        for x, y in zip(a, b):
            torch.testing.assert_close(x[0], y[0])
        self.assertGreater((a[1][1:]-b[1][1:]).abs().max().item(), 0)

    def test_bilateral_sweep_preserves_mirrors_and_parameter_budget(self):
        model = self.ablated(bilateral_sweep=True)
        ego, left = observation(x=.12, y=.61, vx=0, vy=0)
        left[..., 8:10] = torch.tensor([.45, .25])
        right = left.clone()
        right[..., 1] *= -1
        def motor(m, objects):
            return m.policy(ego, objects, m.initial(1), intent_noise=torch.zeros(1, 1))[0]
        action = motor(model, left)
        torch.testing.assert_close(action * torch.tensor([[1., -1.]]), motor(model, right), atol=2e-5, rtol=2e-5)
        self.assertGreater((action-motor(self.model, left)).abs().max().item(), 1e-4)
        self.assertEqual(model.budget()["deployment_parameters"], self.model.budget()["deployment_parameters"])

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

    def test_static_restarts_have_an_uncleared_wall_and_tight_starts_are_valid(self):
        from channel_competition.paper_worlds import egress_batch
        from channel_competition.paper_proxy import signed_gaps
        specs, _ = curriculum_batch(101, 1, 32, 64)
        for case in specs:
            if case["pattern"] in ("narrow_gaps", "staggered"):
                self.assertLess(case["start"][0], max(obj["center"][0] for obj in case["objects"]))
        specs, rng = egress_batch(101, 2, 64)
        world = pack_worlds(specs, rng, 2, "cpu", randomized=True, potential_horizon_m=3)
        gaps, limits = signed_gaps(world.start, world.actors[:, 0], world.extent, world.limits)
        self.assertTrue((gaps > 0).all() and (limits > 0).all())
        self.assertGreater(((gaps > 0.009) & (gaps < 0.1)).sum().item(), 10)
        self.assertLess(4*world.geodesic.amax().item(), 12.0)

    def test_approach_curriculum_keeps_remaining_travel_and_safe_footprints(self):
        from channel_competition.paper_worlds import approach_curriculum
        from channel_competition.paper_proxy import signed_gaps
        specs, rng = curriculum_batch(101, 4, 10_011, 64)
        original = np.array([s["start"] for s in specs])
        approach_curriculum(specs, rng, 0.0)
        world = pack_worlds(specs, rng, 2, "cpu", randomized=True)
        changed = np.any(original != np.array([s["start"] for s in specs]), axis=1)
        self.assertGreater(changed.sum(), 20)
        boxes = world.actors[:, 0]
        gap, boundary = signed_gaps(world.start, boxes, world.extent, world.limits)
        self.assertTrue((gap[changed] > 0.09).all() and (boundary[changed] > 0.09).all())
        far = boxes[..., 0] + boxes[..., 8]*boxes[..., 10].cos().abs() + boxes[..., 9]*boxes[..., 10].sin().abs()
        far = torch.where(boxes[..., 7]>0, far, -10.0).amax(-1)
        self.assertTrue(((far-world.start[:, 0])[changed] > 0.35).all())

    def test_proxy_oblique_completion_agrees_with_legged_task_direction(self):
        from common.go2.completion import obstacle_region_cleared
        from channel_competition.paper_proxy import advance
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
        from channel_competition.train_e2e import log_prob, reset_episode, rollout_noise, select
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

    def test_no_intent_erases_prior_and_noise_in_eager_and_onnx(self):
        from importlib.util import find_spec
        ablated = self.ablated(no_intent_ablation=True)
        state = ablated.initial(1)
        state[3].fill_(0.85)
        noise = torch.ones_like(state[3])
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            path = Path(folder)/"no_intent.onnx"
            export_policy(ablated, path)
            runtimes = [PolicyRuntime(path, ablated.recurrent_state_names)]
            if find_spec("openvino"):
                runtimes.append(PolicyRuntime(path, ablated.recurrent_state_names, "openvino"))
            compiled = [state for _ in runtimes]
            for dt in (0.10, 0.14):
                mean, _, nxt, trace = ablated.policy(self.ego, self.objects, state, dt, False, intent_noise=noise)
                opposite = (*state[:3], -state[3], *state[4:])
                other, _, _, mirror = ablated.policy(self.ego, self.objects, opposite, dt, False, intent_noise=-noise)
                torch.testing.assert_close(mean, other)
                torch.testing.assert_close(trace["local_goal_population"], mirror["local_goal_population"])
                self.assertEqual(nxt[3].count_nonzero().item(), 0)
                for i, runtime in enumerate(runtimes):
                    cmd, compiled[i], values = runtime.step(self.ego, self.objects, compiled[i], dt, noise)
                    torch.testing.assert_close(cmd, ablated.decode(mean), atol=2e-4, rtol=1e-4)
                    self.assertEqual(values["intent"].count_nonzero().item(), 0)
                    for got, expected in zip(compiled[i], nxt):
                        torch.testing.assert_close(got, expected, atol=2e-4, rtol=1e-4)
                state = nxt

    def test_resume_accepts_only_extension_of_same_physical_protocol(self):
        from channel_competition.paper_benchmark import compatible_extension
        previous = dict(suite="heldout100", cases=["a"], models="final", bio_checkpoint="v37",
                        onnx_backend="openvino", protocol_round=3, layout_seed=10, controllers=["a","b"])
        requested = dict(previous, controllers=["a","b","core_no_intent"])
        self.assertTrue(compatible_extension(previous, requested))
        self.assertFalse(compatible_extension(previous, dict(requested, controllers=["a","core_no_intent"])))
        self.assertFalse(compatible_extension(previous, dict(requested, layout_seed=11)))
        requested.pop("onnx_backend")
        self.assertFalse(compatible_extension(previous, requested))

    def test_pooled_comparisons_pair_seed_and_case(self):
        from channel_competition.paper_statistics import paired
        def observation(method, seed, passed):
            return dict(preset=f"{method}_s{seed}", case="same_layout", safe_completed=passed,
                        completion_time_s=1.0 if passed else None, min_clearance_m=.1, mean_ms=2.)
        ours = [observation("core", 101, True), observation("core", 202, False)]
        other = [observation("gru", 202, True), observation("gru", 101, False)]
        test = paired(ours, other, by_seed=True)
        self.assertEqual((test["n"], test["mcnemar"]["ours_only"], test["mcnemar"]["other_only"]), (2,1,1))
        with self.assertRaises(ValueError):
            paired(ours, other[:1], by_seed=True)


if __name__ == "__main__":
    unittest.main()
