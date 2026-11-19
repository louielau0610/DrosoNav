import unittest

import torch

from channel_competition.wall_retention import FlyWallRetentionNetwork


class WallRetentionTests(unittest.TestCase):
    def test_padding_order_and_motion_in_the_same_observed_boxes(self):
        model = FlyWallRetentionNetwork()
        boxes = torch.zeros(4, 3, 13)
        boxes[:3, 0, 7:10] = torch.tensor([1., .18, 1.05])
        boxes[1, 2, 7:10] = torch.tensor([1., .22, .28])
        reliability = torch.zeros(4, 3)
        reliability[2, 0] = .9
        expected = torch.tensor([.87, .06, .087, 0.])
        torch.testing.assert_close(model.surface_evidence(boxes,reliability),expected)
        torch.testing.assert_close(model.surface_evidence(boxes.flip([1]),reliability.flip([1])),expected)
        # A positive fitted intercept must still leave a vacant field unchanged.
        features = torch.zeros(1, 2, 4)
        features[..., :2] = torch.tensor([.2,.4])
        sides, gate = model.combined_sides(features)
        torch.testing.assert_close(sides,features[:, 0, :2])
        self.assertEqual(gate.item(), 0.)
