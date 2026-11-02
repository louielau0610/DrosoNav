import unittest
import numpy as np
import torch
from research.flynav_v03.features import Frontend, stack_records
from research.flynav_v03.model import FlyNav, LC4Branch, LocalBranch
from research.flynav_v03.world import World, make_scene
from research.flynav_v01.collision_scenes import contact_time


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from research.flynav_v03.experiment import MODULE
        cls.cfg=json.loads((MODULE/'config.json').read_text())
        torch.set_num_threads(1)
        front=Frontend();world=World(make_scene(303029,cls.cfg),cls.cfg)
        records=[]
        for _ in range(5):
            image,mask=world.render();r=front.step(image,.1,mask)
            if r is not None:records.append(r)
            world.step(0)
        cls.records=records
        cls.x={k:torch.tensor(v[None]) for k,v in stack_records(records).items()}

    def test_real_axes_and_cached_projection(self):
        b=LC4Branch()
        self.assertEqual(tuple(b.K_L.shape),(71,867))
        self.assertEqual(tuple(b.K_R.shape),(55,875))
        actual=torch.cat([self.x['z'][...,:867]@b.K_L.T,self.x['z'][...,867:]@b.K_R.T],-1)
        torch.testing.assert_close(actual,self.x['cells'],atol=1e-6,rtol=1e-5)
        self.assertEqual(len(torch.unique(b.ids_L)),71)

    def test_gradients_and_support(self):
        torch.manual_seed(41)
        model=FlyNav('BioTrainable');out=model(self.x)
        (out['risk'].sum()+out['action'].sum()).backward()
        self.assertGreater(model.lc4.gain.grad.abs().sum().item(),0)
        self.assertGreater(model.local.outward.grad.abs().sum().item(),0)
        b=LC4Branch('LC4_sparse_tune')
        with torch.no_grad():b.delta_L.fill_(.4)
        self.assertTrue(torch.equal(b.kernel('L')==0,b.K_L==0))
        self.assertTrue(torch.all((b.kernel('L')-b.K_L).abs()<=.25*b.K_L+1e-8))
        b(self.x).sum().backward()
        self.assertGreater(b.delta_L.grad.abs().sum().item(),0)

    def test_shapes_causal_prefix_and_seed(self):
        torch.manual_seed(42);a=FlyNav('BioTrainable')
        torch.manual_seed(42);b=FlyNav('BioTrainable')
        ya,yb=a(self.x),b(self.x)
        self.assertEqual(tuple(ya['action'].shape),(1,4,9))
        torch.testing.assert_close(ya['risk'],yb['risk'])
        prefix=a({k:v[:,:2] for k,v in self.x.items()})
        torch.testing.assert_close(prefix['risk'],ya['risk'][:,:2])
        optimizer=torch.optim.Adam(a.parameters(),lr=.01)
        old=a.risk_head[0].weight.detach().clone()
        ya['risk'].sum().backward();optimizer.step()
        self.assertFalse(torch.equal(old,a.risk_head[0].weight))

    def test_world_contact_and_delay(self):
        self.assertAlmostEqual(contact_time([1,0],[-1,0],.2,2),.8)
        self.assertEqual(contact_time([1,.5],[-1,0],.2,2),float('inf'))
        scene=make_scene(303029,self.cfg)
        scene.update(positions=[[.3,0]],velocity=[[0,0]],radii=[.1],phase=[[1,2,3]])
        world=World(scene,self.cfg)
        first=world.step(0)
        self.assertEqual(first['measured'][0],0)
        for _ in range(20):
            result=world.step(0)
            if result['collision']:break
        self.assertTrue(result['collision'])

    def test_scrambled_cache_and_budget(self):
        b=LC4Branch(scrambled=True)
        actual=torch.cat([self.x['z'][...,:867]@b.K_L.T,self.x['z'][...,867:]@b.K_R.T],-1)
        torch.testing.assert_close(actual,self.x['scrambled_cells'],atol=1e-6,rtol=1e-5)
        bio=FlyNav('BioTrainable').counts()['risk_trainable']
        artificial=FlyNav('UnstructuredSmall').counts()['risk_trainable']
        self.assertLess(abs(bio-artificial)/bio,.1)

    def test_direction_scramble_changes_support_not_arm_labels(self):
        x={'exc':torch.ones(1,2,72),'inh':torch.zeros(1,2,72),
           'exc_scrambled':torch.zeros(1,2,72),'inh_scrambled':torch.ones(1,2,72),
           'local_valid':torch.ones(1,2,72)}
        self.assertGreater(LocalBranch()(x).sum().item(),0)
        self.assertEqual(LocalBranch(scrambled=True)(x).sum().item(),0)

    def test_teacher_stops_prediction_at_goal(self):
        scene=make_scene(303029,self.cfg)
        scene.update(positions=[[5.,5.]],velocity=[[0.,0.]],radii=[.1],phase=[[1.,2.,3.]],goal=[.8,0.])
        world=World(scene,self.cfg)
        for _ in range(30):
            result=world.step(world.teacher())
            if result['success'] or result['collision']:break
        self.assertTrue(result['success'])
        self.assertFalse(result['collision'])


if __name__=='__main__':unittest.main()
