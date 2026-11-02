"""Mechanism distinctions, paired controls and trainable-filter gradients."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from research.flynav_v01.lplc2_v02 import LocalOpponent,direction_channels,geometric_ttc
from research.flynav_v01.v02_scenes import make_counterfactuals,frames
from research.flynav_v01.v02_benchmark import BASES,make_view,model_inputs
from research.flynav_v01.v02_learning import fit_spatial,predict_spatial,summary_prefix
import research.flynav_v01.v02_learning as learning

MODULE=Path(__file__).resolve().parent


class V02Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=json.loads((MODULE/'v02_config.json').read_text(encoding='utf-8'))
        cls.video=json.loads((MODULE/'video_config.json').read_text(encoding='utf-8'))

    def test_direction_channels_and_nonlinear_order(self):
        f=np.array([[[2.,-3.]]])
        np.testing.assert_array_equal(direction_channels(f),[[[2,0,0,3]]])
        # Local rectification retains separated positive evidence cancelled globally.
        self.assertGreater(np.maximum([1.,-1.],0).mean(),max(np.mean([1.,-1.]),0))

    def test_mechanism_responses_and_reset(self):
        local=LocalOpponent(self.video['image_shape'],self.video['radial'],self.config)
        yy,xx=np.mgrid[:128,:128]
        flow=np.stack([xx-64,yy-64],axis=-1)*.1
        response,_=local.step(flow,np.ones((128,128),bool),1/30)
        self.assertGreater(response['L2-no-time'][4],0)
        self.assertLess(response['L2'][4],response['L2-no-time'][4])
        self.assertGreater(response['L2-no-time'][4],response['L2-permuted'][4])
        local.reset()
        again,_=local.step(flow,np.ones((128,128),bool),1/30)
        np.testing.assert_allclose(response['L2'],again['L2'])
        local.reset()
        contracted,_=local.step(-flow,np.ones((128,128),bool),1/30)
        self.assertEqual(contracted['L2-no-time'][4],0)
        local.reset()
        translation,_=local.step(np.broadcast_to([1.,0.],flow.shape),np.ones((128,128),bool),1/30)
        self.assertAlmostEqual(translation['L0'][4],0,places=12)
        self.assertGreater(translation['L1'][4],0)

    def test_initial_image_and_contact_pairs(self):
        scenes=make_counterfactuals(self.config)
        self.assertEqual(len(scenes),1400)
        for split,count in self.config['split_groups'].items():
            self.assertEqual(len({s['group'] for s in scenes if s['split']==split}),count)
        for i in range(0,len(scenes),2):
            a,b=scenes[i:i+2]
            self.assertEqual((a['label'],b['label']),(0,1))
            self.assertEqual(a['group'],b['group'])
            self.assertGreater(b['contact_seconds'],0)
        # One pair of each condition, including actual partial occlusion and noise.
        for i in range(0,20,2):
            a=next(frames(scenes[i],self.config,(128,128)))
            b=next(frames(scenes[i+1],self.config,(128,128)))
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)

    def test_matching_and_label_independent_perturbation(self):
        rng=np.random.default_rng(2)
        raw={}
        for k in BASES:
            d=4 if k in ('LC4','MOMENT') else 64 if k=='LEARNED' else 12 if k=='DIRECT' else 9
            v=rng.random((4,3,d));v[rng.random(v.shape)<.1]=np.nan
            if k=='FRACTION':v=np.nan_to_num(v)
            raw[k]=v;raw[k+'__complete']=np.isfinite(v)
        v,c=make_view(raw,'matched',self.config)
        for k in BASES[:10]:
            np.testing.assert_array_equal(np.isfinite(v[k]),np.isfinite(v['L0']))
        marker,_,_=model_inputs(v,c,'MASK-only')
        np.testing.assert_array_equal(marker[0::2],marker[1::2])
        p,pc=make_view(raw,'perturbed',self.config)
        for k in BASES:
            np.testing.assert_array_equal(np.isfinite(p[k][0::2]),np.isfinite(p[k][1::2]))
        original=raw['L2'].copy()
        make_view(raw,'perturbed',self.config)
        np.testing.assert_array_equal(raw['L2'],original)

    def test_ttc_affine_geometry(self):
        yy,xx=np.mgrid[:128,:128]
        flow=np.stack([xx-64,yy-64],axis=-1)*.5+np.array([3.,-2.])
        self.assertAlmostEqual(geometric_ttc(flow,np.ones((128,128),bool),[[64,64]]),.5)
        summary=summary_prefix(np.array([[[1.],[np.nan],[3.]]]),np.array([[[True],[False],[True]]]))
        self.assertEqual(summary[0,-1,1],2.)

    def test_selected_replay_matches_full(self):
        yy,xx=np.mgrid[:128,:128]
        flow=np.stack([xx-61,yy-65],axis=-1)*.03
        valid=np.ones((128,128),bool)
        full=LocalOpponent(self.video['image_shape'],self.video['radial'],self.config)
        response,_=full.step(flow,valid,1/30)
        for name in ['L0','L1','L2']:
            local=LocalOpponent(self.video['image_shape'],self.video['radial'],self.config)
            result,_=local.step_selected(name,flow,valid,1/30)
            np.testing.assert_allclose(result,response[name],equal_nan=True)

    def test_global_rect_removes_local_rect_in_interaction(self):
        local=LocalOpponent(self.video['image_shape'],self.video['radial'],self.config)
        e=np.zeros((1,4,2));i=np.zeros_like(e)
        e[:,:2]=2.;i[:,2:]=2.
        self.assertAlmostEqual(local.branch_score(e,i,'global_rect')[0],4/9)

    def test_learned_filter_gradient_and_fit(self):
        rng=np.random.default_rng(5)
        q=rng.normal(size=(24,3,4));y=(q[:,-1,0]>0).astype(float)
        markers=rng.normal(size=(24,2))
        original=learning.minimize

        def checked(fun,x,**kwargs):
            loss,gradient=fun(x)
            for i in range(len(x)):
                plus=x.copy();minus=x.copy();plus[i]+=1e-6;minus[i]-=1e-6
                numerical=(fun(plus)[0]-fun(minus)[0])/2e-6
                self.assertAlmostEqual(numerical,gradient[i],places=5)
            return original(fun,x,**kwargs)

        with patch.object(learning,'minimize',checked):
            state=fit_spatial(q,markers,y,41,self.config)
        scores=predict_spatial(state,q,np.repeat(markers[:,None,:],3,axis=1))[:,-1]
        self.assertGreater(scores[y==1].mean(),scores[y==0].mean())


if __name__=='__main__':unittest.main()
