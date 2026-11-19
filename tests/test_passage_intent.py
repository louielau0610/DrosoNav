import math
import unittest

import torch

from channel_competition.passage_intent import FlySurfacePassageIntentNetwork


class PassageIntentTests(unittest.TestCase):
    def test_parallel_surface_gap_is_invariant_to_body_rotation(self):
        model = FlySurfacePassageIntentNetwork()
        boxes = torch.zeros(1, 2, 13)
        boxes[0, :, 8:10] = torch.tensor([[.18,1.05],[.22,.28]])
        centers = torch.tensor([[[2.,-1.],[1.1,2.]]])
        for angle in (0., .7):
            c, s = math.cos(angle), math.sin(angle)
            rotated = centers @ torch.tensor([[c,s],[-s,c]])
            gaps = model.section_gaps(boxes, rotated, torch.full((1,2),angle))
            self.assertAlmostEqual(gaps[0,0,1].item(), .5, places=5)

    def test_retention_uses_the_side_of_the_held_intent(self):
        model = FlySurfacePassageIntentNetwork()
        held = torch.tensor([[-1.3],[1.3],[-.2],[-1.3]])
        sides = torch.tensor([[0.,1.],[1.,0.],[0.,1.],[1.,0.]])
        limit = torch.nn.functional.softplus(model.raw_held_limit).item()
        expected = torch.tensor([[-limit],[limit],[-.2],[-1.3]])
        torch.testing.assert_close(model.retained_intent(held,sides), expected)
