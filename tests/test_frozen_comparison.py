import unittest

import torch

from channel_competition.frozen_comparison import ORIGINAL, pooled_background


class MotionHistoryComparison(unittest.TestCase):
    def test_only_a_concurrent_moving_track_can_mask_an_onset(self):
        keys = torch.tensor([[1.,2.]])
        state = (keys,torch.ones_like(keys),torch.tensor([[.1,.85]]))
        sources = torch.ones(1,2,2)
        args = (sources,state,.1,torch.tensor(.1),torch.tensor([.2,.5]))
        for neighbor_speed in (0.,.9):
            moving = torch.tensor([[1.,neighbor_speed]])
            normal,_,response = ORIGINAL(keys,moving,*args)
            pooled,_,shared = pooled_background(keys,moving,*args)
            for a,b in zip(normal,pooled,strict=True):
                torch.testing.assert_close(a,b)
            self.assertEqual(response[0,0].item(),1.)
            self.assertEqual(shared[0,0].item(),float(neighbor_speed==0.))
            _,_,reordered = pooled_background(keys.flip([1]),moving.flip([1]),*args)
            torch.testing.assert_close(shared,reordered.flip([1]))
