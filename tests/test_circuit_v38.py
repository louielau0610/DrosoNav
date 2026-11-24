"""Tests for v38 continuous source-aware yielding, ablations and classical baseline."""

import unittest

import numpy as np
import torch

from channel_competition.bio_navigation import DEFAULT_CHECKPOINT, model_from_checkpoint
from channel_competition.circuit_v38 import CircuitV38Config, FlySourceYieldNetwork
from channel_competition.classical_navigation import ClassicalNavigator
from channel_competition.object_motion import smooth_fraction


class CircuitV38Tests(unittest.TestCase):
    def test_negative_stop_room_does_not_veto_positive_lateness(self):
        v37 = model_from_checkpoint(torch.load(DEFAULT_CHECKPOINT, map_location="cpu", weights_only=True)).eval()
        v38 = FlySourceYieldNetwork.from_v37_checkpoint(DEFAULT_CHECKPOINT)

        # Returning/oblique encounter: already inside braking distance (stop_room < 0),
        # but obstacle arrives before robot can clear (late > 0).
        margins = torch.tensor([[[-0.50, 0.80], [-0.50, 1.40], [-0.50, -0.40]]])
        v37_conf = smooth_fraction(v37.choice_logits(margins), 0.0, 2.0)
        v38_conf = smooth_fraction(v38.choice_logits(margins), 0.0, 2.0)

        # v37 is crushed to zero by negative stop_room; v38 writes strong yield confidence.
        self.assertLess(float(v37_conf[0, 0]), 0.05)
        self.assertGreater(float(v38_conf[0, 0]), 0.50)
        self.assertGreater(float(v38_conf[0, 1]), 0.90)
        # When late < 0 (robot cleanly beats obstacle), v38 stays silent.
        self.assertEqual(float(v38_conf[0, 2]), 0.0)

    def test_source_aware_upstream_withdrawal_attenuates_positive_drive_only(self):
        v38 = FlySourceYieldNetwork.from_v37_checkpoint(
            DEFAULT_CHECKPOINT,
            config=CircuitV38Config(fix_upstream_withdrawal=True, fix_wall_commitment=False),
        )
        # fields: across, along, span_n, span_u, speed, axis_x, normal_x, normal_y, source, moving
        fields = torch.zeros(1, 8, 10)
        fields[0, 0] = torch.tensor([0.6, 0.5, 0.5, 0.5, 0.8, 0.0, 1.0, 0.0, 0.5, 1.0])
        native_pos = torch.tensor([[0.6]])
        suppress_travel = torch.zeros(1, 8)
        suppress_turn = torch.zeros(1, 8)
        suppress_turn[0, 0] = 1.0

        eff = v38.forward_withdrawal(fields, native_pos, suppress_travel, suppress_turn)
        self.assertGreater(float(eff[0, 0]), 0.5)
        reduced = v38.passage_travel(torch.tensor([0.6]), torch.tensor([0.0]))
        self.assertLess(float(reduced[0]), 0.25)

        # When inherited drive is already negative, upstream withdrawal does not add reverse.
        neg = v38.passage_travel(torch.tensor([-0.4]), torch.tensor([0.0]))
        self.assertAlmostEqual(float(neg[0]), -0.4, places=5)

        # Rear pursuer / behind-center path (across <= 0, low normal_x) must not withdraw escape drive.
        rear_fields = torch.zeros(1, 8, 10)
        rear_fields[0, 0] = torch.tensor([-0.2, 0.5, 0.5, 0.5, 1.1, 0.99, 0.12, 0.0, 0.5, 1.0])
        v38.forward_withdrawal(rear_fields, native_pos, suppress_travel, suppress_turn)
        escape = v38.passage_travel(torch.tensor([0.6]), torch.tensor([0.0]))
        self.assertAlmostEqual(float(escape[0]), 0.6, places=5)

    def test_classical_mppi_and_dwa_produce_bounded_commands(self):
        from types import SimpleNamespace

        course = SimpleNamespace(goal=np.array([8.0, 0.0, 0.0]), limits=[-1.5, 10.0, -3.0, 3.0])
        tracks = SimpleNamespace(tracks={})
        for method in ("mppi", "dwa"):
            nav = ClassicalNavigator(course, method=method, seed=1, parameters={"route_guidance": True, "mppi_samples": 32})
            cmd = nav.command(np.zeros(3), np.zeros(2), 0.01, tracks, step=0)
            self.assertEqual(cmd.shape, (2,))
            self.assertTrue(np.all(np.isfinite(cmd)))
            self.assertGreaterEqual(cmd[0], -nav.p.reverse_limit_mps - 1e-6)
            self.assertLessEqual(cmd[0], nav.p.forward_limit_mps + 1e-6)
            self.assertLessEqual(abs(cmd[1]), nav.p.turn_limit_rps + 1e-6)


if __name__ == "__main__":
    unittest.main()
