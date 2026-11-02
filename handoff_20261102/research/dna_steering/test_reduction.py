"""Algebraic identities and a conventional recurrence, independent of fitting."""
import unittest
import numpy as np
from scipy.signal import lfilter
from .envs import Config
from .phase3_models import BioIntervention
from .reduction import coefficients, competitive_readout


class ReductionTests(unittest.TestCase):
    def test_discrete_transfer_matches_causal_implementation(self):
        rng = np.random.default_rng(1031)
        # Labeled synthetic probes only; sampling tests identity, not animal physiology.
        drive = rng.normal(0, .3, 500)
        for _ in range(4):
            p = [rng.uniform(0,16),rng.uniform(.1,16),.2,rng.uniform(.02,.12),rng.uniform(.02,.48),0.]
            for variant in ["no_competition","no_fast","no_slow","swap"]:
                pol = BioIntervention(variant,p,1,Config())
                actual = [float(pol.act(np.array([[np.sin(x),np.cos(x),0,0,.2]]))[0]) for x in drive]
                b,a,_ = coefficients(p,.02,variant)
                np.testing.assert_allclose(actual,lfilter(b,a,drive),atol=2e-12,rtol=1e-11)

    def test_competition_gain_bound_and_zero_difference(self):
        rng = np.random.default_rng(1032)
        f,s = rng.normal(size=(2,1000))
        q = f+s
        for c in [0.,.02882113838314526,.4,.8,1.]:
            u = competitive_readout(f,s,c)
            self.assertTrue(np.all(u*q >= -1e-13))
            self.assertTrue(np.all(np.abs(u) >= np.abs(q)-1e-13))
            self.assertTrue(np.all(np.abs(u) <= (1+c)*np.abs(q)+1e-13))
            np.testing.assert_allclose(competitive_readout(f,-f,c),0,atol=1e-14)

    def test_dc_gain_and_swap_interpretation(self):
        p = [6.,4.,.2,.03,.12,0.]
        for kind,expected in [("no_competition",4.),("no_fast",4.),("no_slow",0.),("swap",10.)]:
            b,a,_ = coefficients(p,.02,kind)
            self.assertAlmostEqual(float(b.sum()/a.sum()),expected,places=10)


if __name__ == "__main__":
    unittest.main()
