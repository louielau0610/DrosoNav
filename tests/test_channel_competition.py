"""Contracts that distinguish motor cancellation from feedback gating."""
import unittest
import numpy as np
from channel_competition.control import HandoffAdapter, HandoffParameters


class HandoffContracts(unittest.TestCase):
    def test_metadata_retains_limits_and_role(self):
        for method in HandoffAdapter.methods:
            metadata=HandoffAdapter(method).metadata()
            self.assertEqual(metadata['limits']['wheel_offset_rad_s'],3.)
            self.assertIn('SAME-TICK',metadata['ownership'])

    def run_adapter(self, adapter, n=80, desired=(0.,0.), measured=(.3,.3)):
        q=np.arange(16,dtype=float)/10
        v=np.r_[np.zeros(12),[3.,5.,3.,5.]]
        packet=dict(dq=np.r_[np.zeros(12),[4.,6.,4.,6.]])
        for _ in range(n):
            adapter.prepare(desired,measured,packet)
            x,y=adapter.apply(q,v)
        return x,y,q,v

    def test_disabled_is_exact_nominal_for_every_method(self):
        p=HandoffParameters(cancel_gain=0.,sensory_gain=0.,allocation_gain=0.)
        for method in HandoffAdapter.methods:
            x,y,q,v=self.run_adapter(HandoffAdapter(method,p))
            np.testing.assert_array_equal(x,q)
            np.testing.assert_array_equal(y,v)

    def test_cut_changes_sensory_branch_preserving_motor_computation(self):
        coupled,cut=HandoffAdapter('coupled'),HandoffAdapter('independent')
        self.run_adapter(coupled);self.run_adapter(cut)
        np.testing.assert_array_equal(coupled.signals['motor'],cut.signals['motor'])
        self.assertGreater(np.max(coupled.signals['sensory_gain']-cut.signals['sensory_gain']),.05)
        self.assertGreater(np.max(np.abs(coupled.signals['request']-cut.signals['request'])),.01)

    def test_orthogonal_pattern_and_leg_targets_not_cancelled(self):
        a=HandoffAdapter('motor',HandoffParameters(sensory_gain=0.))
        x,y,q,v=self.run_adapter(a)
        np.testing.assert_array_equal(x,q)
        np.testing.assert_array_equal(y[:12],v[:12])
        self.assertTrue((a.signals['drive']*a.signals['nominal_pools']>=0).all())
        self.assertLessEqual(np.max(abs(y-v)),3.+1e-12)

    def test_current_acceleration_request_does_not_trigger_cancellation(self):
        a=HandoffAdapter('coupled')
        self.run_adapter(a,desired=(.5,.5),measured=(.2,.2))
        np.testing.assert_array_equal(a.signals['motor'],np.zeros(2))

    def test_requires_fresh_inputs_and_respects_slew(self):
        a=HandoffAdapter('coupled');last=np.zeros(4)
        for sign in [1]*20+[-1]*20:
            a.prepare([0.,0.],[sign*.4,sign*.6],dict(dq=np.r_[np.zeros(12),np.full(4,sign*6.)]))
            a.apply(np.zeros(16),np.r_[np.zeros(12),np.full(4,sign*8.)])
            self.assertLessEqual(np.max(abs(a.wheel-last)),.3+1e-12)
            self.assertLessEqual(np.max(abs(a.wheel)),3.+1e-12)
            last=a.wheel.copy()
        with self.assertRaises(RuntimeError):a.apply(np.zeros(16),np.zeros(16))

    def test_window_cut_preserves_state_and_changes_only_gate_source(self):
        a,b=HandoffAdapter('coupled'),HandoffAdapter('coupled')
        self.run_adapter(a,20);self.run_adapter(b,20)
        np.testing.assert_array_equal(a.state(),b.state())
        b.link_enabled=False
        self.run_adapter(a,1);self.run_adapter(b,1)
        np.testing.assert_array_equal(a.signals['motor'],b.signals['motor'])
        self.assertGreater(np.max(abs(a.signals['sensory_gain']-b.signals['sensory_gain'])),0)


if __name__=='__main__':unittest.main()
