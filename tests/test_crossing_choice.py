import unittest

import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.crossing_choice import FlyCrossingChoiceNetwork
from tests.test_motion_anticipation import observation


class CrossingChoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.parent = model_from_checkpoint(torch.load(
            "channel_competition/models/passage_response_01/margin_direction.pt", map_location="cpu", weights_only=True))

    def candidate(self):
        model = FlyCrossingChoiceNetwork(self.parent.p)
        model.load_state_dict({**model.state_dict(), **self.parent.state_dict()})
        model.response_lag_s.fill_(.2)
        return model

    def test_arrival_order_and_stopping_distance_are_separate(self):
        model = self.candidate()
        geometry = torch.tensor([[[.9, 1.2, .5, .4, .6, 0., 1., 0.],
                                  [.2, 1.2, .5, .4, .6, 0., 1., 0.],
                                  [.9, 2.2, .5, .4, .6, 0., 1., 0.]]])
        margins, _, _ = model.timing(geometry, torch.tensor([.5]))
        torch.testing.assert_close(margins[0, :, 0], torch.tensor([.3, -.4, .3]))
        expected_late = .6*(1.4/.9 + .2*(1.-.5/.9)) - .8
        self.assertAlmostEqual(float(margins[0, 0, 1]), expected_late, places=5)
        self.assertGreater(expected_late, 0.)
        self.assertLess(float(margins[0, 2, 1]), 0.)

    @torch.no_grad()
    def test_memory_follows_its_track_and_zero_withdrawal_preserves_native_commands(self):
        model = self.candidate()
        model.withdrawal.zero_()
        model.choice_bias.fill_(-100.)
        ego, boxes = observation((.5, 1.4), (0., -.7))
        boxes[:, 1] = boxes[:, 0]
        keys = torch.zeros_like(boxes[..., :1])
        keys[0, :2, 0] = torch.tensor([7., 9.])
        keyed = torch.cat((boxes, keys), -1)
        state = model.initial(1)
        state[4][0, 0] = 9.
        state[-1][0, 0] = .8
        opts = dict(intent=torch.tensor([[.3]]), with_value=False)
        new, _, updated, record = model.policy(ego, keyed, state, **opts)
        old, _, _, old_record = self.parent.policy(ego, keyed, state[:-1], **opts)
        torch.testing.assert_close(model.motor_command(new, record), self.parent.motor_command(old, old_record),
                                   atol=0., rtol=0.)
        self.assertGreater(float(updated[-1][0, 1]), .7)
        self.assertEqual(float(updated[-1][0, 0]), 0.)
        for name, tensor in zip(model.recurrent_state_names, updated, strict=True):
            torch.testing.assert_close(record[name], tensor)
