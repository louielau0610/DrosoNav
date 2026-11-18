"""Physical trace packing preserves the actual behavior policy likelihood."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from common.experiment import save_json
from channel_competition.bio_navigation import BioParameters,BioNavigator
from channel_competition.fly_navigation import FlyTemporalRiskNetwork
from channel_competition.physical_learning import pack_rollouts


class PhysicalLikelihoodTests(unittest.TestCase):
    def make_record(self,folder):
        model=FlyTemporalRiskNetwork(BioParameters(object_slots=8))
        checkpoint=folder/'controller.pt'
        torch.save(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict()),checkpoint)
        course=SimpleNamespace(goal=np.array([5.,0.,0.]),limits=[-2.,8.,-3.,3.])
        nav=BioNavigator(course,checkpoint,sampling_mode='joint',sampling_seed=18)
        for step in (0,5):
            nav.command(np.array([step*.01,0.,0.]),np.array([.4,0.]),.01,SimpleNamespace(tracks={}),step)
        path=folder/'trace.json';save_json(path,nav.trace)
        source=folder/'synthetic_positions.npz'
        np.savez(source,time=np.arange(10)*.02,pose=np.array([[i*.01,0.,0.] for i in range(10)]),command=np.zeros((10,2)))
        row=dict(source=str(source),controller=dict(trace=str(path)),elapsed_s=.2,
            spec=dict(start=[0.,0.,0.],goal=course.goal.tolist(),limits=course.limits),
            safe_completed=False,collision=False,tilt_violation=False)
        return nav.model,row,nav.trace

    def test_sample_time_density_and_legacy_trace_agree(self):
        with TemporaryDirectory() as temp:
            model,row,trace=self.make_record(Path(temp))
            expected=torch.tensor([x['behavior_log_prob'] for x in trace])
            data,_=pack_rollouts(model,[row])
            torch.testing.assert_close(data['log_prob'][:2,0],expected,atol=0.,rtol=0.)
            for item in trace:item.pop('behavior_log_prob')
            save_json(Path(row['controller']['trace']),trace)
            legacy,_=pack_rollouts(model,[row])
            torch.testing.assert_close(legacy['log_prob'][:2,0],expected,atol=0.,rtol=0.)

    def test_actual_command_mismatch_still_rejected(self):
        with TemporaryDirectory() as temp:
            model,row,trace=self.make_record(Path(temp))
            trace[0]['command'][0]+=.1
            save_json(Path(row['controller']['trace']),trace)
            with self.assertRaisesRegex(ValueError,'Physical action replay mismatch'):
                pack_rollouts(model,[row])


if __name__=='__main__':unittest.main()
