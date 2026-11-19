import unittest

import torch

from channel_competition.object_motion import same_tracks
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.wall_entry import FlyProgressWallEntryNetwork, FlyStableWallEntryNetwork, FlyWallEntryNetwork
from channel_competition.wall_entry_learning import PARENT


class WallEntryTests(unittest.TestCase):
    def test_mirroring_preserves_wall_relative_progress(self):
        model = FlyWallEntryNetwork()
        boxes = torch.zeros(1,2,13)
        boxes[0,0] = torch.tensor([.1,-.3,.05,.1,0.,.1,0.,1.,.18,.75,.6,.8,7.])
        ego = torch.zeros(1,13)
        ego[0,4:6] = torch.tensor([.6,-.3])
        mirrored,other = boxes.clone(),ego.clone()
        mirrored[..., [1,3,10]] *= -1.
        other[:,5] *= -1.
        torch.testing.assert_close(model.local_geometry(ego,boxes),model.local_geometry(other,mirrored))

    def test_reordered_and_new_tracks_receive_their_own_memory(self):
        model = FlyWallEntryNetwork()
        keys = torch.tensor([[4.,8.,0.]])
        updated = torch.tensor([[8.,3.,4.]])
        stored = torch.tensor([[.2,.8,0.]])
        prev = (same_tracks(updated,keys).float()*stored[:,None,:]).sum(-1)
        memory,_ = model.integrate(torch.ones_like(stored),torch.zeros_like(stored),prev,.1)
        self.assertEqual(memory[0,1].item(),0.)
        self.assertGreater(memory[0,0].item(),memory[0,2].item())

    def test_stable_selector_runs_through_the_existing_motion_encoder(self):
        parent = model_from_checkpoint(torch.load(PARENT,map_location="cpu",weights_only=True))
        model = FlyStableWallEntryNetwork(parent.p)
        model.load_state_dict({**model.state_dict(),**parent.state_dict()})
        ego = torch.zeros(1,13)
        ego[:,3] = 1.
        boxes = torch.zeros(1,model.p.object_slots,13)
        with torch.no_grad():
            command,state,neural = model.step(ego,boxes,model.initial(1),generator=torch.Generator().manual_seed(4))
        self.assertTrue(command.isfinite().all())
        self.assertEqual(len(state),len(parent.initial(1))+2)
        self.assertEqual(neural["wall_retention_activity"].item(),0.)

    def test_forward_progress_only_suppresses_new_recruitment_for_that_track(self):
        model = FlyProgressWallEntryNetwork()
        local = torch.zeros(1,2,12)
        local[...,1] = 1.
        local[...,9] = .7
        keys,old = torch.tensor([[8.,2.]]),torch.tensor([[2.,8.]])
        matched = same_tracks(keys,old).float()
        previous = torch.tensor([[0.,1.]])
        _,(allowed,) = model.permission(None,torch.ones_like(previous),matched,(previous,),local)
        torch.testing.assert_close(allowed,torch.tensor([[1.,0.]]))
