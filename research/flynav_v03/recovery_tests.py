"""Focused checks for metadata boundaries, replay diversity and causal prefixes."""
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from research.flynav_v03.dagger_collect import KEYS
from research.flynav_v03.recovery_data import classify
from research.flynav_v03.recovery_train import make_plan,tensors
from research.flynav_v03.recovery_world import capture,restore,observe,rollout
from research.flynav_v03.world import World,make_scene
from research.flynav_v03.features import Frontend
from research.flynav_v03.dagger_collect import world_snapshot,collect_episode


class RecoveryChecks(unittest.TestCase):
    def config(self):return json.loads(Path(__file__).with_name('recovery_config.json').read_text())

    def test_recovery_priority_and_full_history_requirement(self):
        cfg=self.config();world=dict(robot_radius=.15,goal_tolerance=.35,dt=.1)
        scene=dict(goal=[5.,0.],radii=[.16]);history=[]
        for i in range(11):history.append(dict(position=[0.,0.],heading=i*.1,motion=[.3,0.],pending=[.3,0.],obstacles=[[.4,0.]]))
        self.assertEqual(classify(scene,world,history,cfg),1)
        for s in history:s['obstacles']=[[3.,0.]]
        self.assertEqual(classify(scene,world,history,cfg),2)
        for i,s in enumerate(history):s['position']=[i*.08,0.]
        self.assertEqual(classify(scene,world,history,cfg),3)
        self.assertEqual(classify(scene,world,history[-1:],cfg),0)

    def test_recovery_quota_and_finite_repetition_caps(self):
        cfg=self.config();cfg.update(updates=32,checkpoint_every=16,logical_epoch_updates=4)
        shape=(40,16);bank=dict(loss_valid=np.ones(shape,bool),startup=np.zeros(shape,bool),
            _episode=np.broadcast_to(np.arange(40)[:,None],shape).copy(),_source=np.zeros(shape,np.int8),
            _type=np.zeros(shape,np.int32),_segment=np.arange(640).reshape(shape))
        bank['startup'][:,0]=True;bank['_source'][20:]=1
        bank['_type'][:,4:]=1
        bank['_type'][0,4]=3;bank['_type'][1,4]=2
        plan,stats,summary,counts,max_epoch=make_plan(bank,cfg,41,'Recovery')
        self.assertEqual(int((bank['_type'].ravel()[plan]>0).sum()),int(np.floor(plan.size*.15)))
        self.assertLessEqual(int(max_epoch.max()),4)
        self.assertTrue(all(s['maximum_episode_in_batch']<=4 for s in stats))
        self.assertEqual(sum(s['shortfall'] for s in stats),0)
        self.assertGreater(summary['distinct_recovery_states'],30)
        self.assertLessEqual(summary['maximum_recovery_full_pool_epoch_repeat'],4)
        epoch_updates=int(np.ceil(bank['loss_valid'].sum()/cfg['batch_size']))
        for start in range(0,len(plan),epoch_updates):
            counts=np.bincount(plan[start:start+epoch_updates].ravel(),minlength=640)
            self.assertLessEqual(int(counts[4]),4);self.assertLessEqual(int(counts[20]),4)
        self.assertGreater(sum(s['recovery_type_fallbacks'] for s in stats),0)

    def test_metadata_excluded_from_policy_and_prefix_censored(self):
        bank={k:np.broadcast_to(np.arange(16)[None,:,None],(3,16,4)).copy().astype(np.float32) for k in KEYS}
        bank['action']=np.zeros((3,16),np.int64);bank['_type']=np.ones((3,16),np.int32)
        x,_,times=tensors(bank,np.array([0,17,35]))
        self.assertEqual(set(x),set(KEYS))
        for i,t in enumerate(times):self.assertTrue(torch.all(x['context'][i,t:]==float(t)))

    def test_snapshot_restores_noise_flow_history_and_action_queue(self):
        world=json.loads(Path(__file__).with_name('config.json').read_text());env=World(make_scene(303030,world),world,'noise')
        front=Frontend();history=[];states=[]
        for action in [7,0,1,1,3,7,0]:
            states.append(world_snapshot(env));observe(env,front,history);env.step(action)
        states.append(world_snapshot(env));saved=capture(env,front,history,states,[],source='unit_test',kind=2)
        copied,copied_front,copied_history,copied_states=restore(saved,world)
        a,*_=observe(env,front,history);b,*_=observe(copied,copied_front,copied_history)
        for key in KEYS:np.testing.assert_allclose(a[key],b[key],equal_nan=True)
        self.assertEqual(len(history),len(copied_history));self.assertEqual(saved['remaining_steps'],world['policy_steps']-env.steps)
        env.step(2);copied.step(2)
        np.testing.assert_array_equal(env.position,copied.position);np.testing.assert_array_equal(env.pending,copied.pending)

    def test_full_rollout_preserves_existing_student_execution(self):
        class Student:
            def __call__(self,x):
                n,t=x['context'].shape[:2];z=torch.zeros(n,t,9);z[:,:,1]=1
                return dict(action=z)
        world=json.loads(Path(__file__).with_name('config.json').read_text());world['policy_steps']=8
        scene=make_scene(303030,world);a,ta,*_=collect_episode(Student(),scene,world,query_expert=False,condition='noise')
        b,tb=rollout(Student(),scene,world,self.config(),condition='noise')
        self.assertEqual(b['teacher_queries'],0)
        self.assertEqual([(r['queued_action'],r['executed_action']) for r in ta],[(r['queued_action'],r['executed_action']) for r in tb])
        for x,y in zip(ta,tb):
            np.testing.assert_array_equal(x['after']['position'],y['after']['position'])
            self.assertEqual(x['after']['heading'],y['after']['heading'])


if __name__=='__main__':unittest.main()
