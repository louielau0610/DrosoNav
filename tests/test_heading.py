import unittest
import numpy as np

from common.go2w.navigation import DT, wrap
from common.go2w.sensory_interface import HeadingCues
from transient_persistent.heading import HeadingState, HeadingParameters


class HeadingTests(unittest.TestCase):
    def test_delayed_cues_and_missing_values_do_not_leak(self):
        a,b=HeadingCues(1),HeadingCues(1)
        for step in range(8):
            left=a.sample(0.,step,noise=(0.,0.))
            right=b.sample(2. if step==6 else 0.,step,noise=(0.,0.))
            for x,y in zip(left,right): np.testing.assert_array_equal(x['yaw'],y['yaw'])
        self.assertEqual(b.sample(0.,8,visible=(False,False))[0]['yaw'][0],2.)
        b.sample(0.,9)
        p=b.sample(3.,10)[0]
        self.assertFalse(p['valid'].any()); np.testing.assert_array_equal(p['yaw'],[0.,0.])

    def test_ring_retains_and_updates_heading_without_cues(self):
        state=HeadingState('ring')
        state.update(0.,[dict(step=0,yaw=np.array([.4,.4]),valid=np.ones(2,dtype=bool))],0)
        for step in range(1,251): out=state.update(.25,[],step)
        self.assertLess(abs(wrap(out['heading']-(.4+250*DT*.25))),.02)
        self.assertGreater(out['concentration'],.7)
        self.assertTrue(np.all(out['activity']>=0.)); self.assertAlmostEqual(out['activity'].sum(),1.)

    def test_reliability_downweights_the_inconsistent_source(self):
        for method in ('adaptive','ring'):
            state=HeadingState(method,HeadingParameters(reliability_tau=.3))
            for step in range(150):
                cue=np.array([.7,0.]) if step>10 else np.zeros(2)
                packets=[dict(step=step,yaw=cue,valid=np.ones(2,dtype=bool))] if step%2==0 else []
                out=state.update(0.,packets,step)
            self.assertLess(out['weights'][0],out['weights'][1])

    def test_heading_wrap_and_order_symmetry(self):
        for method in ('complementary','ring'):
            a,b=HeadingState(method),HeadingState(method)
            for step in range(100):
                yaw=wrap(3.1+.2*DT*step)
                packets=[dict(step=step,yaw=np.array([yaw+.02,yaw-.02]),valid=np.ones(2,dtype=bool))]
                x=a.update(.2,packets,step)
                packets[0]['yaw']=packets[0]['yaw'][::-1]
                y=b.update(.2,packets,step)
            self.assertLess(abs(wrap(x['heading']-y['heading'])),1e-10)

    def test_kalman_estimates_gyro_bias_from_stationary_cues(self):
        state=HeadingState('kalman',HeadingParameters(process_variance=1e-6))
        for step in range(1000):
            packets=[dict(step=step,yaw=np.zeros(2),valid=np.ones(2,dtype=bool))] if step%2==0 else []
            out=state.update(.04,packets,step)
        self.assertLess(abs(out['heading']),.02)
        self.assertLess(abs(out['bias']-.04),.01)
