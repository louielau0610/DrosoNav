import unittest
import torch

from channel_competition.train import init_readouts


class PassageRecoveryTests(unittest.TestCase):
    def test_withdrawal_is_local_to_an_object_with_a_yield_response(self):
        model = init_readouts()
        model.cross_mix.fill_(1.0)
        fields = torch.zeros(1, 2, 10)
        output = model.forward_withdrawal(
            fields, torch.zeros(1, 1), torch.zeros(1, 2), torch.tensor([[0.8, 0.0]])
        )
        torch.testing.assert_close(output, torch.tensor([[0.4, 0.0]]))

    def test_mirroring_intention_and_wall_end_preserves_early_cue(self):
        local = torch.zeros(1, 2, 14)
        local[0, :, 10] = torch.tensor([1.0, -0.3])
        local[0, :, 11] = torch.tensor([-0.3, 0.5])
        held = torch.tensor([[1.4]])
        cue = init_readouts().early_cue(local, held)
        local[..., 11] *= -1.0
        torch.testing.assert_close(cue, init_readouts().early_cue(local, -held))
