import unittest
import torch

from channel_competition.passage_recovery_fit import student
from channel_competition.passage_recovery_learning import BASE
from channel_competition.bio_navigation import model_from_checkpoint


class PassageRecoveryTests(unittest.TestCase):
    def test_disabled_readouts_preserve_parent_with_a_track_change(self):
        parent = model_from_checkpoint(torch.load(BASE,map_location="cpu",weights_only=True))
        model = student()
        ego = torch.zeros(1,13)
        ego[:,0] = 1.
        ego[:,3] = 1.
        box = torch.zeros(1,model.p.object_slots,13)
        box[0,0] = torch.tensor([.4,-.2,0.,.4,0.,.05,.1,1.,.22,.28,.6,.8,9.])
        rngs = [torch.Generator().manual_seed(111) for _ in range(2)]
        left,right = parent.initial(1),model.initial(1)
        with torch.no_grad():
            for _ in range(5):
                a,left,_ = parent.step(ego,box,left,generator=rngs[0])
                b,right,_ = model.step(ego,box,right,generator=rngs[1])
                torch.testing.assert_close(a,b,atol=0,rtol=0)
                box = box.roll(1,dims=1)

    def test_withdrawal_is_local_to_an_object_with_a_yield_response(self):
        model = student()
        model.cross_mix.fill_(1.)
        fields = torch.zeros(1,2,10)
        output = model.forward_withdrawal(fields,torch.zeros(1,1),torch.zeros(1,2),torch.tensor([[.8,0.]]))
        torch.testing.assert_close(output,torch.tensor([[.4,0.]]))

    def test_mirroring_intention_and_wall_end_preserves_early_cue(self):
        local = torch.zeros(1,2,14)
        local[0,:,10] = torch.tensor([1.,-.3])
        local[0,:,11] = torch.tensor([-.3,.5])
        held = torch.tensor([[1.4]])
        cue = student().early_cue(local,held)
        local[...,11] *= -1.
        torch.testing.assert_close(cue,student().early_cue(local,-held))
