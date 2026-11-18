"""The short curriculum and prefix evaluation retain the stated task semantics."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from common.experiment import save_json
from channel_competition.bio_training import moving_objects
from channel_competition.gru_curriculum import short_cases, physical_cutoff, explicit_world, AvoidanceCurriculum
from channel_competition.mixed_training import MixedSequenceWorlds


class GRUCurriculumTests(unittest.TestCase):
    def test_one_wall_mirrors_and_continuously_moving_crossing(self):
        cases=short_cases()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'cases.json'; save_json(path,cases)
            worlds=MixedSequenceWorlds(path,None,'cpu',.5)
            world=explicit_world(worlds,None,'cpu',4)
        self.assertEqual(world['barrier_count'].tolist(),[1,1,1,1])
        self.assertTrue(torch.equal(world['pose'],torch.zeros(4,3)))
        at_crossing=moving_objects(world,8.)
        torch.testing.assert_close(at_crossing[[1,3],1,1],torch.zeros(2),atol=1e-6,rtol=0)
        torch.testing.assert_close(at_crossing[[1,3],1,3],torch.tensor([-.3,.3]))
        self.assertEqual(cases[1]['spec']['goal'],cases[3]['spec']['goal'])
        self.assertEqual(cases[1]['spec']['objects'][0]['center'][1],-cases[3]['spec']['objects'][0]['center'][1])

    def test_40_second_prefix_excludes_later_contact_and_arrival(self):
        n=3000; arrays=dict(time=np.arange(n)*.02,pose=np.zeros((n,3)),
            true_speed_mps=np.zeros(n),tilt=np.zeros(n),true_arrival=np.zeros(n,dtype=bool))
        arrays['pose'][-1,0]=1.; arrays['true_arrival'][-1]=True
        row=dict(spec=dict(goal=[1.,0.,0.],limits=[-2.,3.,-2.,2.]),
            contact_events=[dict(physics_time_s=45.)],first_true_arrival_s=60.)
        early=physical_cutoff(row,arrays,40.);late=physical_cutoff(row,arrays,80.)
        self.assertFalse(early['arrived']); self.assertFalse(early['actual_collision'])
        self.assertTrue(late['arrived']); self.assertTrue(late['actual_collision'])
        self.assertFalse(late['safe_completed'])

    def test_avoidance_curriculum_contains_no_empty_or_arrival_resets(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'cases.json';save_json(path,short_cases())
            worlds=AvoidanceCurriculum(path,None,'cpu',.5)
            first=worlds.sample(32,torch.Generator().manual_seed(1),None,mixed_fraction=0.)
            second=worlds.sample(32,torch.Generator().manual_seed(1),None,mixed_fraction=.5)
        self.assertEqual(int(first['subtask'].sum()),0)
        self.assertEqual(int(second['subtask'].sum()),16)
        self.assertTrue((first['actors'][:,:,7].sum(-1)==1).all())
        self.assertTrue((second['actors'][:,:,7].sum(-1)>=1).all())
        self.assertTrue((second['pose']==0).all())
        self.assertEqual(second['success_mode'],'obstacle_clearance')


if __name__=='__main__':unittest.main()
