"""Ordinary arbitration preserves braking and the physical action contract."""
import unittest
import numpy as np

from channel_competition.arbitration import ArbitrationAdapter, ArbitrationParameters
from channel_competition.experiment import route
from active_disturbance.sp_authority import Pulse


class ArbitrationTests(unittest.TestCase):
    def test_priority_preserves_braking_but_suppresses_aggravating_acceleration(self):
        for speed in (0., .6):
            adapter=ArbitrationAdapter('priority',ArbitrationParameters(1.,.25,1.))
            adapter.prepare([speed,0.],[.2,0.],dict(dq=np.r_[np.zeros(12),np.full(4,5.)]))
            adapter.apply(np.zeros(16),np.zeros(16))
            if speed==0.:
                np.testing.assert_allclose(adapter.signals['request'],adapter.signals['common']+adapter.signals['traction'])
            else:
                np.testing.assert_allclose(adapter.signals['request'],adapter.signals['traction'])

    def test_all_methods_share_bounds_slew_and_unchanged_leg_targets(self):
        for method in ArbitrationAdapter.methods:
            adapter=ArbitrationAdapter(method);last=np.zeros(4)
            for sign in (1.,1.,-1.,-1.):
                adapter.prepare([sign*.6,sign*.8],[-sign*.3,-sign*.5],dict(dq=np.r_[np.zeros(12),np.full(4,sign*6.)]))
                q=np.arange(16,dtype=float);v=np.zeros(16)
                changed_q,changed_v=adapter.apply(q,v)
                np.testing.assert_array_equal(changed_q,q)
                self.assertLessEqual(np.max(abs(changed_v[12:])),3.+1e-12)
                self.assertLessEqual(np.max(abs(adapter.wheel-last)),.3+1e-12)
                last=adapter.wheel.copy()
            with self.assertRaises(RuntimeError):adapter.apply(q,v)

    def test_task_mirror_and_stop_goals(self):
        poses,_,phases=route({});mirrored,_,_=route(dict(mirror=-1))
        np.testing.assert_allclose(poses[:,0],mirrored[:,0])
        np.testing.assert_allclose(poses[:,1:],-mirrored[:,1:])
        for i,phase in enumerate(phases):
            if phase.startswith('stop'):np.testing.assert_array_equal(poses[i],poses[i+1])

    def test_diagnostic_pulse_is_zero_outside_window_and_obeys_sp_bounds(self):
        pulse=Pulse([4.,-4.,4.,-4.],1.)
        activity=np.full((4,2),.5);zero=np.zeros((4,3))
        for t in (.9,1.,1.03,1.06,1.1):
            pulse.time=t;out=pulse.correct(activity,zero,zero,np.ones((4,3)),np.zeros(4),1.5)
            self.assertLessEqual(np.max(abs(out-activity)),.15+1e-12)
            if t!=1.03:np.testing.assert_allclose(out,activity,atol=1e-12)


if __name__=='__main__':unittest.main()
