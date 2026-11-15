"""Authority, causal input boundary and trainability of direct neural control."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from channel_competition.bio_navigation import BioNavigator, SplitNavigationNetwork
from channel_competition.bio_training import sample_world, rollout
from common.go2w.dynamic_sensing import ObstacleTracks


class DirectNeuralTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        self.model=SplitNavigationNetwork()

    def test_both_populations_causally_reach_motors(self):
        ego=torch.randn(1,13);objects=torch.zeros(1,4,8)
        state=self.model.initial(1)
        for _ in range(20):_,state,_=self.model.step(ego,objects,state)
        original=self.model.step(ego,objects,state)[0]
        for start in (0,self.model.p.units):
            changed=[s.clone() for s in state]
            for s in changed[:3]:s[:,start:start+self.model.p.units]=0.
            result=self.model.step(ego,objects,tuple(changed))[0]
            self.assertGreater(float((original-result).detach().abs().max()),1e-5)

    def test_adapter_passes_neural_motors_through_between_updates(self):
        with TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'model.pt'
            torch.save(dict(parameters=asdict(self.model.p),model=self.model.state_dict()),checkpoint)
            # Only information available to navigation is supplied, no schedule.
            course=SimpleNamespace(goal=np.array([8.,0.,0.]),limits=[-1.,9.3,-2.8,2.8])
            nav=BioNavigator(course,checkpoint)
            tracks=ObstacleTracks()
            for step in range(20):
                command=nav.command(np.array([1.,0.,0.]),np.zeros(2),.001,tracks,step)
                np.testing.assert_array_equal(command,nav.state[-1][0].detach().numpy())
            self.assertEqual(nav.updates,4)
            self.assertEqual(nav.budget()['public_planner_calls'],0)

    def test_proxy_loss_trains_sensing_recurrence_gate_and_motor_readout(self):
        generator=torch.Generator().manual_seed(11)
        world=sample_world(6,'cpu',generator,'avoid')
        # Include the slow P->H synapse filling before checking gate gradients.
        loss,_=rollout(self.model,world,40,generator)
        loss.backward()
        for name in ('object_encoder.0.weight','encoder.0.weight','release.weight','raw','decoder.2.weight'):
            parameter=dict(self.model.named_parameters())[name]
            self.assertIsNotNone(parameter.grad,name)
            self.assertTrue(torch.isfinite(parameter.grad).all(),name)
            self.assertGreater(float(parameter.grad.abs().sum()),0.,name)

    @torch.no_grad()
    def test_split_recurrence_holds_cue_and_inhibition_releases_it(self):
        n=self.model.p.units
        # Controlled cue isolates the circuit motif from the learned encoder.
        for parameter in self.model.encoder.parameters():parameter.zero_()
        self.model.release.weight.zero_()
        self.model.encoder[-1].bias[n:]=-8.
        self.model.encoder[-1].bias[2:6]=1.
        ego=torch.zeros(1,13);objects=torch.zeros(1,4,8)
        state=self.model.initial(1)
        for _ in range(30):_,state,_=self.model.step(ego,objects,state)
        self.model.encoder[-1].bias[:n]=0.
        cut=tuple(value.clone() for value in state)
        for _ in range(100):
            _,state,_=self.model.step(ego,objects,state)
            _,cut,_=self.model.step(ego,objects,cut,intervention='no_recurrence')
        self.assertGreater(float(state[0][0,:n].max()),.8)
        self.assertGreater(float(state[0][0,n:2*n].max()),.8)
        self.assertLess(float(cut[0][0,:2*n].max()),.01)
        self.model.encoder[-1].bias[n:]=8.
        for _ in range(100):_,state,_=self.model.step(ego,objects,state)
        self.assertLess(float(state[0][0,:2*n].max()),.01)


if __name__=='__main__':unittest.main()
