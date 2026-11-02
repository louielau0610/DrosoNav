"""Small functional checks for the new runtime and training contracts."""
import unittest
import cv2
import numpy as np
import torch
from research.flynav_v03.engineer_vision import MotionVision
from research.flynav_v03.engineer_model import EngineeringPolicy
from research.flynav_v03.engineer_run import read,teacher_targets,observation
from research.flynav_v03.features import ROOT
from research.flynav_v03.dynamic_world import DynamicWorld,make_dynamic_scene

class EngineeringChecks(unittest.TestCase):
    def test_large_motion(self):
        rng=np.random.default_rng(4);image=cv2.GaussianBlur(rng.random((128,128)).astype(np.float32),(3,3),.7)
        shifted=cv2.warpAffine(image,np.array([[1,0,4],[0,1,0]],np.float32),(128,128),borderMode=cv2.BORDER_REFLECT)
        v=MotionVision();v.step(image,np.ones_like(image,bool),[0,0,0],[0,0])
        out=v.step(shifted,np.ones_like(image,bool),[0,0,0],[0,0])
        self.assertGreater(out['flow_coverage'],.5)
        grid=out['visual'][128:224].reshape(32,3)
        self.assertGreater(float(np.median(grid[:,0])),.3)

    def test_teacher_and_controls(self):
        world=read(ROOT/'research/flynav_v03/config.json');env=DynamicWorld(make_dynamic_scene(9103029,world,'static'),world)
        a,c,valid=teacher_targets(env);self.assertEqual(a,env.teacher());self.assertEqual(c.shape,(9,))
        o=observation(env,MotionVision(),7,0);self.assertEqual(o['control'].shape,(18,));self.assertEqual(o['visual'].shape,(288,))
        for name in ['Small','Bio']:
            m=EngineeringPolicy(name);a,h=m.act(o);self.assertIn(a,range(9));self.assertEqual(tuple(h.shape),(1,1,48))
            self.assertLess(sum(p.numel() for p in m.parameters() if p.requires_grad),60000)

    def test_stop_preserves_history(self):
        v=MotionVision();image=np.full((128,128),.55,np.float32);cv2.circle(image,(60,64),12,.3,-1)
        for _ in range(5):out=v.step(image,np.ones_like(image,bool),[0,0,0],[0,0])
        self.assertGreater(out['objects'][:,7].sum(),0)
        self.assertTrue(np.isfinite(out['visual']).all())

    def test_rotation_compensation(self):
        rng=np.random.default_rng(7);image=cv2.GaussianBlur(rng.random((128,128)).astype(np.float32),(3,3),.7)
        angle=.04;c,s=np.cos(angle),np.sin(angle);k=np.array([[64,0,63.5],[0,64,63.5],[0,0,1.]])
        h=k@np.array([[c,0,s],[0,1,0],[-s,0,c]])@np.linalg.inv(k)
        changed=cv2.warpPerspective(image,h,(128,128),borderMode=cv2.BORDER_REFLECT)
        outputs=[]
        for omega in [0,angle/.1]:
            vision=MotionVision();vision.step(image,np.ones_like(image,bool),[0,0,0],[0,0])
            out=vision.step(changed,np.ones_like(image,bool),[0,0,angle],[0,omega])
            outputs.append(abs(out['visual'][128:224].reshape(4,8,3)[1:3,2:6,0]).mean())
        self.assertLess(outputs[1],outputs[0]*.5)

if __name__=='__main__':
    torch.set_num_threads(1);cv2.setNumThreads(1);unittest.main()
