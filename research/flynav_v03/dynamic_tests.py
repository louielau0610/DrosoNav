"""Focused checks for the new physical/interface contracts; no historical study reruns."""
import unittest
from pathlib import Path
import numpy as np
from research.flynav_v03.dynamic_world import DynamicWorld, make_dynamic_scene, CATEGORIES
from research.flynav_v03.world import World, ACTIONS
from research.flynav_v03.dynamic_run import read, without_motion, collect_block
from research.flynav_v03.dagger_evaluate import load_policy
from research.flynav_v03.features import ROOT

CFG=read(Path(__file__).with_name('config.json'))


class DynamicContracts(unittest.TestCase):
    def test_static_robot_delay_and_swept_physics_match(self):
        scene=make_dynamic_scene(703029,CFG,'static')
        a=World(scene,CFG);b=DynamicWorld(scene,CFG)
        for action in [0,1,4,7,8,2,3]*3:
            previous=b.pending.copy();ra=a.step(action);rb=b.step(action)
            np.testing.assert_array_equal(rb['executed'],previous)
            np.testing.assert_allclose(a.position,b.position,atol=1e-12)
            np.testing.assert_allclose(a.motion,b.motion,atol=1e-12)
            self.assertEqual(ra['collision'],rb['collision'])

    def test_bounded_continuous_obstacles_and_no_contact_yield(self):
        for i,kind in enumerate(CATEGORIES[1:]):
            scene=make_dynamic_scene(703030+i,CFG,kind,'hard');env=DynamicWorld(scene,CFG)
            for j in range(80):
                p=env.obstacles.copy();v=env.velocities.copy();env._subtime=0
                displacement=env.obstacle_increment(.02);dv=env.velocities-v
                self.assertLessEqual(float(np.linalg.norm(dv,axis=1).max()),.7*.02+1e-10)
                self.assertLessEqual(float(np.linalg.norm(displacement,axis=1).max()),.7*.02+1e-10)
                self.assertLessEqual(float(np.linalg.norm(env.velocities,axis=1).max()),.7+1e-10)
                # Moving the robot onto an obstacle cannot change the obstacle command.
                other=DynamicWorld(scene,CFG);other.time=env.time;other.velocities=v.copy();other._subtime=0;other.position=p[0].copy()
                np.testing.assert_allclose(other.obstacle_increment(.02),displacement,atol=1e-12)
                env.obstacles+=displacement;env.time+=.02

    def test_motion_pair_same_current_picture_distinct_past(self):
        scenes=[];anchor=np.array([2.2,.65])
        for sign in [-1,1]:
            scene=make_dynamic_scene(703039,CFG,'crossing')
            velocity=np.array([0.,sign*.4]);scene['positions'][0]=(anchor-velocity).tolist();scene['velocity'][0]=velocity.tolist()
            scene['motion']['angle'][0]=sign*np.pi/2
            scene['motion']['speed'][0]=.4
            env=DynamicWorld(scene,CFG);first=env.render()[0]
            for _ in range(10):env.step(7)
            scenes.append((first,env.render()[0],env.obstacles.copy()))
        self.assertGreater(float(np.abs(scenes[0][0]-scenes[1][0]).mean()),.001)
        np.testing.assert_allclose(scenes[0][1],scenes[1][1],atol=1e-12)
        np.testing.assert_allclose(scenes[0][2],scenes[1][2],atol=1e-12)

    def test_legal_motion_removal_keeps_observations(self):
        rec={k:np.ones((4,),np.float32) for k in ['image','context','valid','local_valid','column_coverage','q','cells','exc','z']}
        result=without_motion(rec)
        for k in ['image','context','valid','local_valid','column_coverage']:np.testing.assert_array_equal(result[k],rec[k])
        for k in ['q','cells','exc','z']:self.assertEqual(float(result[k].sum()),0.)

    def test_real_feature_collection_exact_budgets_and_identity(self):
        model,_=load_policy(ROOT/'results/flynav_v03_dagger_20261029_01/checkpoints/BioTrainable_DAgger_41_r0.pt')
        scene=make_dynamic_scene(703029,CFG,'crossing','easy')
        bank,trace,queries,cost=collect_block(model,scene,CFG,128,96,.5,41,dict(scene=scene['seed'],seed=41))
        self.assertEqual(len(trace),128);self.assertEqual(len(queries),96)
        self.assertEqual(int(bank['loss_valid'].sum()),96)
        self.assertEqual(cost['environment_steps'],128)
        self.assertTrue(all(q['scene']==703029 for q in queries))
        for previous,current in zip(trace,trace[1:]):
            if previous['episode']==current['episode']:
                np.testing.assert_array_equal(current['executed'],ACTIONS[previous['queued_action']])
        self.assertFalse(any(k in bank for k in ['category','obstacle_velocities','obstacles','gap']))


if __name__=='__main__':unittest.main()
