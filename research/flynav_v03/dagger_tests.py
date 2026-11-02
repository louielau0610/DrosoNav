"""Focused new tests: query boundary, action queue and censored training prefixes."""
import json
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from research.flynav_v03.world import World,make_scene
from research.flynav_v03.dagger_collect import collect_episode,KEYS
from research.flynav_v03.dagger_train import prepare,sample_batch


class ConstantStudent:
    def __call__(self,x):
        n,t=x['context'].shape[:2];value=torch.zeros(n,t,9);value[:,:,0]=10
        return {'action':value}


class DaggerChecks(unittest.TestCase):
    def world(self):
        return json.loads(Path(__file__).with_name('config.json').read_text())

    def test_expert_labels_do_not_control_pure_student_and_queue_is_aligned(self):
        cfg=self.world();cfg['policy_steps']=6;scene=make_scene(303029,cfg)
        traces=[]
        for expert in [1,2]:
            with patch.object(World,'teacher',return_value=expert):
                m,trace,q,bank,_=collect_episode(ConstantStudent(),scene,cfg,beta=0.,query_expert=True)
            self.assertTrue(all(r['queued_action']==r['student_action'] for r in trace))
            self.assertTrue(all(r['executed_action']==trace[i-1]['queued_action'] for i,r in enumerate(trace) if i>0))
            self.assertTrue(all(r['expert_action']==expert and r['observation_time']==r['time'] for r in q))
            self.assertEqual(set(bank)-{'action','loss_valid','startup'},set(KEYS))
            traces.append(trace)
        np.testing.assert_allclose([r['after']['position'] for r in traces[0]],[r['after']['position'] for r in traces[1]])

    def test_exact_label_cap_and_padded_axis(self):
        cfg=self.world();cfg['policy_steps']=8
        m,t,q,bank,_=collect_episode(ConstantStudent(),make_scene(303029,cfg),cfg,expert_only=True,query_limit=2)
        self.assertEqual(len(q),2);self.assertEqual(int(bank['loss_valid'].sum()),2)
        self.assertEqual(tuple(bank['action'].shape),(1,16));self.assertEqual(int(bank['startup'].sum()),1)
        self.assertEqual(m['budget_truncated'],1)

    def test_sampled_prefix_has_no_future_input_and_split_sets_are_disjoint(self):
        b={k:np.broadcast_to(np.arange(16)[None,:,None],(2,16,4)).copy().astype(np.float32) for k in KEYS}
        b.update(action=np.zeros((2,16),np.int64),loss_valid=np.ones((2,16),bool),startup=np.zeros((2,16),bool))
        b['startup'][:,0]=True;prepare(b)
        x,_,time=sample_batch(b,b,np.random.default_rng(41),32)
        for i,t in enumerate(time):self.assertTrue(torch.all(x['context'][i,t:]==float(t)))
        cfg=json.loads(Path(__file__).with_name('dagger_config.json').read_text())
        groups=[set(range(cfg[k+'_base_seed'],cfg[k+'_base_seed']+cfg[k+'_groups'])) for k in ['train','validation','test']]
        self.assertFalse(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
        self.assertEqual(cfg['beta'][-1],0.)


if __name__=='__main__':unittest.main()
