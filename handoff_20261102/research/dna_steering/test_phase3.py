"""Interventions, batched objective parity and the bounded GRU gradient recipe."""
import unittest
import numpy as np
import torch
from .envs import Config,scenarios
from .evaluate import rollout_policy,objective_v2
from .controllers import Controller,INITIAL
from .torch_models import TorchBio,TorchAdapter,build_model,TorchWorlds,phase2_loss,rollout
from .phase3_models import BioIntervention,PopulationObjective,active_bounds,pack,unpack,VARIANTS,policy
from .phase3_gru import truncated_backward
from .phase3_report import paired_interval


class Phase3Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.c=Config(duration=4)
        self.w=scenarios(seed=5100,per_family=2,config=self.c)
        self.p=np.array([6.,6.,.15,.03,.12,.25])

    def test_full_parity_and_intervention_definitions(self):
        init=dict(extra=6.,gain_slow=6.,damping=.15,tau_fast=.03,gap=.12,competition=.25)
        expected=rollout_policy(TorchAdapter(TorchBio(init),6),self.w,self.c)
        actual=rollout_policy(BioIntervention("full",self.p,6,self.c),self.w,self.c)
        np.testing.assert_allclose(actual["command"],expected["command"],atol=1e-4,rtol=0)
        for variant,removed in [("no_fast","fast"),("no_slow","slow")]:
            tr=rollout_policy(BioIntervention(variant,self.p,6,self.c),self.w,self.c)
            np.testing.assert_array_equal(tr[removed],0)
        pol=BioIntervention("swap",self.p,1,self.c)
        obs=np.array([[np.sin(.1),np.cos(.1),0,0,.2]])
        self.assertGreater(float(pol.act(obs)[0]),0)
        for _ in range(500): pol.act(obs)
        self.assertGreater(float(pol.fast[0]),1.)
        self.assertLess(abs(float(pol.slow[0])),1e-8)
        tr=rollout_policy(BioIntervention("no_competition",self.p,6,self.c),self.w,self.c)
        np.testing.assert_allclose(tr["raw"],tr["fast"]+tr["slow"],atol=1e-14)

    def test_population_scores_match_recorded_rollouts(self):
        for kind in VARIANTS+["pid","dual","leadlag","lqr"]:
            active=pack(kind,self.p) if kind in VARIANTS else np.asarray(INITIAL[kind])
            bounds=np.asarray(active_bounds(kind))
            other=(bounds[:,0]+bounds[:,1])/2
            batch=PopulationObjective(kind,self.w,self.c)(np.stack([active,other],axis=1))
            for i,p in enumerate([active,other]):
                trace=rollout_policy(policy(kind,unpack(kind,p),6,self.c),self.w,self.c)
                self.assertAlmostEqual(batch[i],objective_v2(trace,self.w,self.c),places=11)

    def test_active_parameters_preserve_ablated_forward(self):
        for kind in VARIANTS:
            a=BioIntervention(kind,self.p,6,self.c)
            b=BioIntervention(kind,unpack(kind,pack(kind,self.p)),6,self.c)
            np.testing.assert_allclose(rollout_policy(a,self.w,self.c)["command"],
                                       rollout_policy(b,self.w,self.c)["command"],atol=1e-12)

    def test_truncated_gru_forward_loss_and_gradients(self):
        model=build_model("gru",seed=20261031)
        worlds=TorchWorlds(self.w,self.c)
        with torch.no_grad():
            expected=float(phase2_loss(rollout(model,worlds,self.c),worlds,self.c))
        actual=truncated_backward(model,worlds,self.c,chunk=50)
        self.assertAlmostEqual(actual,expected,places=5)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_statistics_pair_world_ids_before_resampling(self):
        # Synthetic unit fixture only: shuffled rows, exact constant paired difference.
        import pandas as pd
        rows=[]
        for name,offset in [("reference",0.),("candidate",.25)]:
            for j in range(6):
                rows.append(dict(controller=name,scenario_id=str(j),family=["step","tracking","disturbance"][j%3],nIAE_rad=j+1+offset))
        frame=pd.DataFrame(rows).sample(frac=1,random_state=7)
        result=paired_interval(frame,"reference","candidate","nIAE_rad",replicates=100)
        self.assertEqual(result["n_worlds"],6)
        for key in ["delta","ci95_low","ci95_high","ci9875_low","ci9875_high"]:
            self.assertAlmostEqual(result[key],.25)


if __name__ == "__main__":
    unittest.main()
