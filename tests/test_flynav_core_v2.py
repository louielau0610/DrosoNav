"""Unit tests for DrosoNav v2 architecture, ablations, proxy DR, curriculum, and baselines."""

from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from channel_competition.flynav_core import FlyNavCore, FlyNavCoreConfig, load_core
from channel_competition.gru_navigation import M2_GRU_V2, load_gru
from channel_competition.paper_proxy import REWARD_V2, advance, initial_plant, pack_worlds
from channel_competition.paper_worlds import (
    BLIND_CONFIRM_SEEDS_V2,
    CONFIRMATORY_SEEDS_V1,
    HELDOUT_LAYOUT_SEED,
    curriculum_batch,
    heldout_suite,
    validation_suite,
    wall,
)
from channel_competition.policy_runtime import PolicyRuntime, export_policy
from channel_competition.train_e2e import new_model


def make_obs(x=0.35, y=-0.85, vx=0.05, vy=0.65):
    ego = torch.tensor([[1.6, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.08, 0.9, 0.9, 0.1, 0.9]])
    objects = torch.zeros(1, 8, 13)
    objects[0, 0] = torch.tensor(
        [x / 4.0, y / 4.0, vx / 1.2, vy / 1.2, 0.35, 0.02, 0.03, 1.0, 0.25, 0.25, 0.0, 1.0, 1.0]
    )
    return ego, objects


class FlyNavCoreV2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.v1 = new_model("flynav_core")
        self.v2 = new_model("flynav_core_v2")

    def test_v2_budget_recurrence_and_strict_roundtrip(self):
        b = self.v2.budget()
        self.assertEqual(b["deployment_parameters"], 912)
        self.assertEqual(b["dynamic_scalars"], 81)
        self.assertEqual(len(self.v2.initial(2)), 6)
        with tempfile.TemporaryDirectory() as folder:
            ckpt = Path(folder) / "v2.pt"
            torch.save(
                dict(
                    architecture=self.v2.architecture,
                    parameters=asdict(self.v2.p),
                    config=asdict(self.v2.config),
                    model=self.v2.state_dict(),
                    training=dict(method="flynav_core_v2", seed=101, profile="v2"),
                ),
                ckpt,
            )
            reloaded, training = load_core(ckpt)
            self.assertTrue(reloaded.config.dynamic_v2)
            self.assertEqual(training["profile"], "v2")
            ego, objects = make_obs()
            with torch.no_grad():
                u1, _, _, _ = self.v2.policy(ego, objects, self.v2.initial(1), with_value=False)
                u2, _, _, _ = reloaded.policy(ego, objects, reloaded.initial(1), with_value=False)
            torch.testing.assert_close(u1, u2)

    def test_v2_mirror_equivariance(self):
        ego = torch.tensor([[1.6, 0.12, 0.05, 0.9987, 0.5, 0.1, 0.4, -0.05, 0.08, 0.9, 0.82, 0.1, 0.9]])
        objects = torch.zeros(1, 8, 13)
        objects[0, 0] = torch.tensor([0.30 / 4, -0.80 / 4, 0.08 / 1.2, 0.65 / 1.2, 0.35, 0.02, 0.03, 1.0, 0.25, 0.25, 0.0, 1.0, 1.0])
        objects[0, 1] = torch.tensor([1.45 / 4, 0.25 / 4, -0.85 / 1.2, -0.22 / 1.2, 0.35, 0.02, 0.03, 1.0, 0.25, 0.25, 0.0, 1.0, 2.0])
        ego_m = ego.clone()
        ego_m[:, [1, 2, 5, 7]] *= -1
        ego_m[:, [9, 10]] = ego_m[:, [10, 9]]
        obj_m = objects.clone()
        obj_m[..., [1, 3, 10]] *= -1
        a, b = self.v2.initial(1), self.v2.initial(1)
        for _ in range(5):
            u, _, a, la = self.v2.policy(ego, objects, a, intent_noise=torch.tensor([[0.3]]))
            v, _, b, lb = self.v2.policy(ego_m, obj_m, b, intent_noise=torch.tensor([[-0.3]]))
            torch.testing.assert_close(u, v * v.new_tensor([1.0, -1.0]), atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(la["local_goal_population"], lb["local_goal_population"].flip(-1))
            torch.testing.assert_close(la["yield_turn"], -lb["yield_turn"], atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(la["yield_retreat"], lb["yield_retreat"], atol=2e-6, rtol=1e-5)

    def test_v2_fixes_encroachment_oblique_oncoming_and_preserves_rear(self):
        # 1a. Entry-band nose encroachment (body center upstream x=0.55m, obstacle approaching at y=0.75m):
        #     v2 holds withdrawal and steps back cleanly out of the swept corridor while v1 still creeps forward.
        ego_slow = torch.tensor([[1.6, 0.0, 0.0, 1.0, 0.15, 0.0, 0.0, 0.0, 0.08, 0.9, 0.9, 0.1, 0.9]])
        _, entry_encroach = make_obs(x=0.55, y=0.75, vx=0.0, vy=-0.75)
        with torch.no_grad():
            cmd1, _, tr1 = self.v1.step(ego_slow, entry_encroach, self.v1.initial(1))
            cmd2, _, tr2 = self.v2.step(ego_slow, entry_encroach, self.v2.initial(1))
        self.assertGreater(tr2["upstream_withdrawal"].item(), 0.70)
        self.assertGreater(tr2["yield_retreat"].item(), 0.50)
        self.assertLess(cmd2[0, 0].item(), -0.05)
        self.assertGreater(cmd1[0, 0].item(), 0.0)
        # Crossing near front line (y=0.35m) moving -y -> bounded positive trailing-side yaw assist.
        _, crossing_front = make_obs(x=0.55, y=0.35, vx=0.0, vy=-0.75)
        with torch.no_grad():
            _, _, tr2_cf = self.v2.step(ego_slow, crossing_front, self.v2.initial(1))
        self.assertGreater(tr2_cf["yield_turn"].item(), 0.05)
        self.assertLessEqual(tr2_cf["yield_turn"].item(), 0.65)

        # 1b. Commit-or-Retreat: once body center is already on the crossing centerline at speed
        #     (x=0.10m, v=0.75m/s, where 8x slower reverse cannot clear), v2.1 releases withdrawal/retreat
        #     and commits forward instead of freezing on the tracks.
        ego_fast = torch.tensor([[1.6, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.08, 0.9, 0.9, 0.1, 0.9]])
        _, on_tracks = make_obs(x=0.10, y=0.75, vx=0.0, vy=-0.85)
        with torch.no_grad():
            cmd2_c, _, tr2_c = self.v2.step(ego_fast, on_tracks, self.v2.initial(1))
        self.assertEqual(tr2_c["upstream_withdrawal"].item(), 0.0)
        self.assertEqual(tr2_c["yield_retreat"].item(), 0.0)
        self.assertGreater(cmd2_c[0, 0].item(), 0.35)

        # 1c. Waiting far upstream (x=1.50m, y=1.10m): zero yield_turn spin and active calm wait_hold.
        _, upstream_wait = make_obs(x=1.50, y=1.10, vx=0.0, vy=-0.75)
        with torch.no_grad():
            _, _, tr2_w = self.v2.step(ego_slow, upstream_wait, self.v2.initial(1))
        self.assertGreater(tr2_w["upstream_withdrawal"].item(), 0.60)
        self.assertEqual(tr2_w["yield_turn"].item(), 0.0)
        self.assertGreater(tr2_w["wait_hold"].item(), 0.50)

        # 1d. Bounded gate_width prevents upstream front_gate collapse even if PPO pushes raw_gate_width huge.
        _, mid_upstream = make_obs(x=0.48, y=0.75, vx=0.0, vy=-0.80)
        saved_gw = self.v2.track_yield.raw_gate_width.detach().clone()
        with torch.no_grad():
            self.v2.track_yield.raw_gate_width.fill_(10.0)
            _, _, tr2_gw = self.v2.step(ego_fast, mid_upstream, self.v2.initial(1))
            self.v2.track_yield.raw_gate_width.copy_(saved_gw)
        self.assertGreater(tr2_gw["upstream_withdrawal"].item(), 0.75)

        # 1e. Oblique crossing obstacle already past its normal (across < 0, normal_x=0.60) must NOT falsely
        #     trigger head-on oncoming yield (prevents dense_mixed_04_L oblique-turn freeze).
        _, oblique_passed = make_obs(x=1.80, y=-1.70, vx=-0.80, vy=0.60)
        with torch.no_grad():
            _, _, tr2_op = self.v2.step(ego_slow, oblique_passed, self.v2.initial(1))
        self.assertLess(tr2_op["track_across_m"][0, 0].item(), -0.20)
        self.assertEqual(tr2_op["upstream_withdrawal"].item(), 0.0)

        # 2. Shallow oblique & pure head-on oncoming obstacles: v1 is blind, v2 yields strongly.
        ego, oncoming = make_obs(x=1.50, y=0.20, vx=-0.90, vy=-0.20)
        _, headon = make_obs(x=1.50, y=0.0, vx=-1.0, vy=0.0)
        with torch.no_grad():
            _, _, tr1_on = self.v1.step(ego, oncoming, self.v1.initial(1))
            cmd2_on, _, tr2_on = self.v2.step(ego, oncoming, self.v2.initial(1))
            cmd2_ho, _, tr2_ho = self.v2.step(ego, headon, self.v2.initial(1))
        self.assertLess(tr1_on["upstream_withdrawal"].item(), 0.05)
        self.assertGreater(tr2_on["upstream_withdrawal"].item(), 0.80)
        self.assertLess(cmd2_on[0, 0].item(), 0.15)
        self.assertGreater(tr2_ho["upstream_withdrawal"].item(), 0.85)
        self.assertLess(cmd2_ho[0, 0].item(), 0.15)

        # 3. Rear pursuer: zero withdrawal, zero retreat, full escape speed.
        _, rear = make_obs(x=-0.85, y=0.04, vx=1.15, vy=0.02)
        with torch.no_grad():
            cmd2_r, _, tr2_r = self.v2.step(ego, rear, self.v2.initial(1))
        self.assertEqual(tr2_r["upstream_withdrawal"].item(), 0.0)
        self.assertEqual(tr2_r["yield_retreat"].item(), 0.0)
        self.assertEqual(tr2_r["yield_turn"].item(), 0.0)
        self.assertGreater(cmd2_r[0, 0].item(), 0.80)

        # 4. Obstacle already behind center moving laterally: zero withdrawal.
        _, behind = make_obs(x=-0.25, y=-0.25, vx=0.0, vy=0.65)
        with torch.no_grad():
            _, _, tr2_b = self.v2.step(ego, behind, self.v2.initial(1))
        self.assertEqual(tr2_b["upstream_withdrawal"].item(), 0.0)

    def test_v2_memory_persists_across_arc_turnaround_slowdown(self):
        ego, moving_obs = make_obs(x=1.10, y=0.60, vx=0.0, vy=-0.75)
        slow_obs = moving_obs.clone()
        slow_obs[..., 2:4] *= 0.05  # Instantaneous slowdown at arc reversal apex
        # Even if PPO pushes raw_yield_tau very negative, the physical floor (>=0.65s) preserves turnaround memory.
        with torch.no_grad():
            self.v2.track_yield.raw_yield_tau.fill_(-10.0)
            _, state, tr_move = self.v2.step(ego, moving_obs, self.v2.initial(1))
            _, _, tr_slow = self.v2.step(ego, slow_obs, state)
        self.assertGreater(tr_move["upstream_withdrawal"].item(), 0.5)
        self.assertGreater(tr_slow["upstream_withdrawal"].item(), 0.4)
        self.assertEqual(tr_slow["yield_retreat"].item(), 0.0)

    def test_v2_ablation_switches_and_gradients(self):
        ego = torch.tensor([[1.6, 0.0, 0.0, 1.0, 0.15, 0.0, 0.0, 0.0, 0.08, 0.9, 0.9, 0.1, 0.9]])
        _, obs = make_obs(x=0.55, y=0.35, vx=0.0, vy=-0.70)
        no_rt = FlyNavCore(replace(self.v2.config, no_yield_retreat_ablation=True, no_yield_steering_ablation=True))
        no_rt.load_state_dict(self.v2.state_dict())
        with torch.no_grad():
            _, _, tr = no_rt.step(ego, obs, no_rt.initial(1))
        self.assertEqual(tr["yield_retreat"].item(), 0.0)
        self.assertEqual(tr["yield_turn"].item(), 0.0)

        state = self.v2.initial(1)
        for _ in range(3):
            act, state, _ = self.v2.step(ego, obs, state)
        act.sum().backward()
        for mod in ("sensory", "directional", "goal", "motor", "track_yield"):
            grads = [p.grad for p in getattr(self.v2, mod).parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.0)

    def test_gru_m2_maxpool_large_shares_v2_frontend_and_roundtrips(self):
        gru = new_model("gru_m2_maxpool_large")
        self.assertEqual(gru.architecture, M2_GRU_V2)
        self.assertTrue(gru.sensory.padding_floor)
        self.assertTrue(gru.directional.motion_corridor)
        # Shared M1+M2 parameters match FlyNavCore v2 bit-for-bit at init.
        for layer in ("sensory", "directional"):
            ref = getattr(self.v2, layer).state_dict()
            for key, value in getattr(gru, layer).state_dict().items():
                torch.testing.assert_close(value, ref[key], rtol=0, atol=0)
        ego, obs = make_obs()
        mean, val, state, _ = gru.policy(ego, obs, gru.initial(1))
        (mean.sum() + val.sum()).backward()
        self.assertIsNotNone(gru.directional.raw_corridor_motion_veto.grad)
        with tempfile.TemporaryDirectory() as folder:
            ckpt = Path(folder) / "gru_v2.pt"
            torch.save(
                dict(
                    architecture=gru.architecture,
                    parameters=asdict(gru.p),
                    model=gru.state_dict(),
                    training=dict(method="gru_m2_maxpool_large", seed=101),
                ),
                ckpt,
            )
            reloaded, _ = load_gru(ckpt)
            self.assertEqual(reloaded.architecture, M2_GRU_V2)

    def test_proxy_action_delay_and_v2_reward(self):
        mover = dict(
            name="cut_in", center=[2.0, -1.5], half_size=[0.25, 0.25], yaw=0.0,
            motion=dict(times=[0.0, 0.2, 2.0], offsets=[[0.0, 0.0], [0.0, 0.0], [0.0, 1.8]], repeat=False),
        )
        spec = dict(pattern="wall", start=[0, 0, 0], goal=[6, 0, 0], limits=[-1, 8, -2.5, 2.5],
                    objects=[mover])
        w0 = pack_worlds([spec], np.random.default_rng(1), 12, "cpu", randomized=False, action_delay_max=0)
        w1 = pack_worlds([spec], np.random.default_rng(1), 12, "cpu", randomized=False, action_delay_max=1,
                         time_cost=REWARD_V2["time"], clearance_gain=REWARD_V2["clearance"],
                         clearance_margin=REWARD_V2["clearance_margin"], failure_penalty=REWARD_V2["failure"],
                         velocity_lag_max=REWARD_V2["velocity_lag_max"])
        self.assertEqual(w0.action_delay.item(), 0)
        self.assertEqual(w1.action_delay.item(), 1)
        # Positions remain exact while velocity ramps smoothly under causal KF lag emulation.
        torch.testing.assert_close(w0.actors[..., :2], w1.actors[..., :2])
        self.assertGreater(w0.actors[0, 3, 0, 3].item(), 0.90)
        self.assertLess(w1.actors[0, 3, 0, 3].item(), 0.50)
        self.assertGreater(w1.actors[0, 9, 0, 3].item(), w1.actors[0, 3, 0, 3].item() + 0.30)
        p0, p1 = initial_plant(w0), initial_plant(w1)
        cmd = torch.tensor([[0.8, 0.0]])
        n0, *_ = advance(w0, p0, cmd, p0.tracks, p0.age)
        n1, *_ = advance(w1, p1, cmd, p1.tracks, p1.age)
        # Under 1-tick action delay, step 0 executes prior command [0, 0] instead of [0.8, 0].
        self.assertGreater(n0.velocity[0, 0].item(), n1.velocity[0, 0].item() + 0.1)

    def test_v2_curriculum_validation_and_blind_seeds_disjoint(self):
        cases, _ = curriculum_batch(101, 4, 1, 100, v2=True)
        self.assertTrue(all(len(c["objects"]) <= 9 for c in cases))
        # Stage 4 v2 retains static_clutter and returning_and_rear well above v1's 5%.
        self.assertGreaterEqual(sum(c["family"] == "static_clutter" for c in cases), 8)
        self.assertGreaterEqual(sum(c["family"] == "returning_and_rear" for c in cases), 8)
        cross_cases, _ = curriculum_batch(101, 2, 1, 64, v2=True)
        two_crosser = [c for c in cross_cases if c["pattern"] == "cross" and len(c["objects"]) == 3]
        self.assertGreater(len(two_crosser), 10)
        val_v2, _ = validation_suite(4, v2=True)
        max_speed = 0.0
        for c in val_v2:
            for o in c["objects"]:
                if "motion" in o and o["name"] != "rear":
                    t, off = np.asarray(o["motion"]["times"]), np.asarray(o["motion"]["offsets"])
                    dt = np.diff(t)
                    v = np.linalg.norm(np.diff(off, axis=0), axis=1) / np.maximum(dt, 1e-6)
                    max_speed = max(max_speed, float(v.max()))
        self.assertGreater(max_speed, 0.70)
        # Blind seeds must be strictly disjoint from historical and v1 confirmatory seeds.
        self.assertTrue(set(BLIND_CONFIRM_SEEDS_V2).isdisjoint({HELDOUT_LAYOUT_SEED, *CONFIRMATORY_SEEDS_V1}))
        for seed in BLIND_CONFIRM_SEEDS_V2:
            self.assertEqual(len(heldout_suite(seed)), 100)

    def test_v2_bootstrap_analyzer_and_holm_adjustment(self):
        from workstation.run_v2_experiment import _cluster_bootstrap

        rows = []
        for ls in (6000311, 6000419):
            for fam in ("static_clutter", "competing_walls", "dynamic_crossing", "returning_and_rear", "dense_mixed"):
                for i in range(1, 5):
                    for side in ("L", "R"):
                        for seed in (101, 202, 303):
                            rows.append(dict(layout_seed=ls, family=fam, layout_pair=f"{fam}_{i:02d}",
                                             preset=f"flynav_core_v2_s{seed}", safe_completed=True, min_clearance_m=0.20))
                            rows.append(dict(layout_seed=ls, family=fam, layout_pair=f"{fam}_{i:02d}",
                                             preset=f"gru_m2_large_s{seed}", safe_completed=(i % 2 == 0), min_clearance_m=0.15))
                            rows.append(dict(layout_seed=ls, family=fam, layout_pair=f"{fam}_{i:02d}",
                                             preset=f"cfc_m2_matched_s{seed}", safe_completed=True, min_clearance_m=0.18))
        res = _cluster_bootstrap(rows, "flynav_core_v2", ["gru_m2_large", "cfc_m2_matched"], n_draws=500, rng_seed=101)
        self.assertEqual(res["n_base_layouts"], 40)
        self.assertAlmostEqual(res["absolute"]["flynav_core_v2"]["pass_rate_pct"], 100.0)
        self.assertAlmostEqual(res["contrasts_vs_ref"]["gru_m2_large"]["diff_pp"], -50.0)
        self.assertLess(res["contrasts_vs_ref"]["gru_m2_large"]["p_holm"], 0.01)
        self.assertEqual(res["contrasts_vs_ref"]["cfc_m2_matched"]["p_holm"], 1.0)

    @unittest.skipUnless(find_spec("onnx") is not None, "onnx package required for export test")
    def test_v2_onnx_export_matches_eager(self):
        ego, obs = make_obs(x=0.15, y=0.65, vx=0.0, vy=-0.70)
        for model in (self.v2, new_model("gru_m2_maxpool_large")):
            with tempfile.TemporaryDirectory() as folder, torch.no_grad():
                path = Path(folder) / "model.onnx"
                export_policy(model, path, telemetry=True)
                rt = PolicyRuntime(path, model.recurrent_state_names, "onnxruntime")
                a, b = model.initial(1), model.initial(1)
                for dt in (0.10, 0.14):
                    noise = torch.tensor([[0.2]])
                    mean, _, a, _ = model.policy(ego, obs, a, dt, False, intent_noise=noise)
                    cmd, b, _ = rt.step(ego, obs, b, dt, noise)
                    torch.testing.assert_close(model.decode(mean), cmd, atol=2e-6, rtol=1e-5)
                    for x, y in zip(a, b):
                        torch.testing.assert_close(x, y, atol=2e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
