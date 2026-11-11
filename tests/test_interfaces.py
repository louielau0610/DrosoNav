"""Behavioral contracts for the new action interface and interventions."""
import unittest
import numpy as np
from transient_persistent.control import Coordinator
from common.go2w.target_adapter import BoundedTargetAdapter
from active_disturbance.control import WheelCoordinator


class InterfaceContracts(unittest.TestCase):

    def test_zero_adapter_preserves_nominal_targets(self):
        a=BoundedTargetAdapter();q=np.linspace(-1,1,16);v=np.arange(16,dtype=float)
        x,y=a.apply(q,v)
        np.testing.assert_array_equal(q,x);np.testing.assert_array_equal(v,y)
        self.assertFalse(np.shares_memory(q,x));self.assertFalse(np.shares_memory(v,y))

    def test_limits_and_reversal_slew(self):
        a=BoundedTargetAdapter();last=np.zeros(4)
        for sign in [1]*30+[-1]*30:
            a.request(wheel=np.full(4,sign*100.),leg=np.full(12,sign))
            q,v=a.apply(np.zeros(16),np.zeros(16))
            self.assertLessEqual(np.abs(v[12:]).max(),3.+1e-12)
            self.assertLessEqual(np.abs(v[12:]-last).max(),.3+1e-12)
            self.assertLessEqual(np.abs(q[:12]).max(),.04+1e-12)
            last=v[12:].copy()
        with self.assertRaises(ValueError):a.request(wheel=[np.nan]*4)

    def test_selective_interventions_preserve_non_target_states(self):
        for part,section in (("fast",slice(0,2)),("slow",slice(2,4))):
            c=Coordinator("motif");c.x[:]=np.arange(8).reshape(2,4)+1;c.integral[:]=2;c.filtered[:]=3
            original=c.x.copy();c.reset_neural_state(part)
            self.assertEqual(c.x[:,section].sum(),0)
            other=slice(2,4) if part=="fast" else slice(0,2)
            np.testing.assert_array_equal(c.x[:,other],original[:,other])
            np.testing.assert_array_equal(c.integral,[2,2]);np.testing.assert_array_equal(c.filtered,[3,3])


    def test_gate_preserves_body_branch_and_zero_strength_matches_sum(self):
        p=dict(dq=np.ones(16),previous_action=np.ones(16)*.2)
        a=BoundedTargetAdapter()
        summed=WheelCoordinator("wheel_sum")
        cut=WheelCoordinator("chief_gate",gate_strength=0.)
        for _ in range(20):
            u=summed.update(np.array([.25,.2]),np.array([.15,0.]),p,a)
            v=cut.update(np.array([.25,.2]),np.array([.15,0.]),p,a)
            np.testing.assert_allclose(u,v,atol=1e-12)

    def test_shared_body_controller_is_not_duplicated_in_wheel_branch(self):
        c=WheelCoordinator("chief_gate",sensory_gain=0.,body_owned=True)
        p=dict(dq=np.ones(16),previous_action=np.ones(16))
        for _ in range(20):
            request=c.update(np.array([.3,.5]),np.array([0.,0.]),p,BoundedTargetAdapter())
            np.testing.assert_array_equal(request,np.zeros(4))
            np.testing.assert_array_equal(c.integral,np.zeros(2))


if __name__=="__main__":unittest.main()
