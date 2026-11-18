"""GRU information parity, recurrent likelihood and ordinary body command contract."""
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
import torch
from common.experiment import save_json
from channel_competition.bio_navigation import BioParameters,model_from_checkpoint
from channel_competition.fly_navigation import FlyMotionDirectionNetwork
from channel_competition.gru_navigation import DirectionalGRUNetwork
from channel_competition.gru_comparison import cases
from channel_competition.mixed_training import MixedSequenceWorlds
from channel_competition.spatial_training import NavigationProxy,collect,ppo_update,random_streams


class GRUComparisonTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        path=Path(self.temp.name)/'cases.json';save_json(path,cases()[0])
        self.worlds=MixedSequenceWorlds(path,None,'cpu',.5)
        self.p=BioParameters(object_slots=8,forward_limit_mps=.9)
        self.gru=DirectionalGRUNetwork(self.p);self.bio=FlyMotionDirectionNetwork(self.p)

    def world(self):return self.worlds.sample(8,torch.Generator().manual_seed(1),None)

    def test_identical_direction_and_signed_motion_information(self):
        env=NavigationProxy(self.world(),torch.Generator().manual_seed(2),noise=False)
        ego,objects=env.observation(self.p);objects[:,:,2:4]=objects.new_tensor([.2,-.3])
        _,a=self.bio.features(ego,objects);_,b=self.gru.features(ego,objects)
        for name in ('directional_field','anticipated_columns','anticipated_velocity_columns','anticipated_brake'):
            torch.testing.assert_close(a[name],b[name])
        old=b['anticipated_velocity_columns'].clone();objects[:,:,2:4]*=-1
        _,changed=self.gru.features(ego,objects)
        self.assertGreater(float((changed['anticipated_velocity_columns']-old).detach().abs().max()),0.)
        self.assertEqual(self.world()['subtask'].max(),2)

    def test_checkpoint_replay_and_value_gradient_isolation(self):
        data,_=collect(self.gru,self.world(),65,torch.Generator().manual_seed(3),streams=random_streams(4))
        for t in (0,31,32,63,64):
            state=tuple(s[t] for s in data['states'])
            mean,_,_,_=self.gru.policy(data['ego'][t],data['objects'][t],state)
            logp=torch.distributions.Normal(mean,self.gru.log_std.exp()).log_prob(data['latent'][t]).sum(-1)
            torch.testing.assert_close(logp,data['log_prob'][t])
        restored=model_from_checkpoint(dict(architecture=self.gru.architecture,parameters=asdict(self.p),model=self.gru.state_dict()))
        a=self.gru.step(data['ego'][0],data['objects'][0],self.gru.initial(8))[0]
        b=restored.step(data['ego'][0],data['objects'][0],restored.initial(8))[0]
        torch.testing.assert_close(a,b)
        self.assertTrue((a[:,0]<=.9).all() and (a[:,0]>=-.25).all() and (a[:,1].abs()<=1.1).all())
        _,value,_,_=self.gru.policy(data['ego'][0],data['objects'][0],self.gru.initial(8))
        (value-1.).square().mean().backward()
        self.assertTrue(all(p.grad is None for name,p in self.gru.named_parameters() if not name.startswith('critic.')))
        result=ppo_update(self.gru,torch.optim.Adam(self.gru.parameters(),lr=.0003),data,torch.Generator().manual_seed(5),epochs=1)
        self.assertGreater(result['optimizer_steps'],0)
        self.assertGreater(float(self.gru.memory.weight_hh.grad.abs().sum()),0.)
        self.assertTrue(all(torch.isfinite(p).all() for p in self.gru.parameters()))

    def test_timing_probe_changes_schedule_only(self):
        train,probes=cases();nominal=probes[0]['spec'];early=probes[1]['spec'];late=probes[2]['spec']
        self.assertEqual(nominal['start'],early['start']);self.assertEqual(nominal['goal'],late['goal'])
        self.assertEqual(nominal['objects'][:-1],early['objects'][:-1])
        for a,b,c in zip(nominal['objects'][-1]['motion']['times'][1:],early['objects'][-1]['motion']['times'][1:],late['objects'][-1]['motion']['times'][1:]):
            self.assertAlmostEqual(a-b,2.);self.assertAlmostEqual(c-a,2.)


if __name__=='__main__':unittest.main()
