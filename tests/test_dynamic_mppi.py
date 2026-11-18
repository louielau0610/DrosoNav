"""Matched future-time obstacle prediction and causal track-age checks."""
import unittest
from types import SimpleNamespace
import numpy as np
from channel_competition.classical_navigation import ClassicalNavigator,tracked_boxes,forecast_boxes,rectangle_gaps


class DynamicMPPITests(unittest.TestCase):
    def test_track_age_and_signed_constant_velocity(self):
        tracks=SimpleNamespace(tracks={'actor':dict(x=np.array([2.,1.,.2,-.5,9.,9.]),
            half_size=np.array([.2,.3]),yaw=.4,step=5)})
        boxes,names=tracked_boxes(tracks,np.zeros(3),step=15)
        self.assertEqual(names,['actor']);self.assertAlmostEqual(boxes[0,7],.2)
        predicted=forecast_boxes(boxes,2.)
        np.testing.assert_allclose(predicted[0,:2],[2.44,-.1])
        np.testing.assert_allclose(predicted[0,2:7],boxes[0,2:7])
        # Forecasting from the age-compensated current state gives the same time.
        np.testing.assert_allclose(forecast_boxes(forecast_boxes(boxes,0.),2.),predicted)
        self.assertEqual(boxes[0,0],2.)

    def test_future_gaps_use_same_time_as_predicted_robot(self):
        course=SimpleNamespace(goal=np.array([4.,0.,0.]),limits=[-3.,7.,-4.,4.])
        nav=ClassicalNavigator(course,'mppi')
        commands=np.zeros((1,20,2));boxes=np.array([[0.,1.5,.2,.2,0.,0.,-.6,0.]])
        poses,_,dynamic=nav.rollout(np.zeros(3),np.zeros(2),commands,boxes,True)
        _,_,frozen=nav.rollout(np.zeros(3),np.zeros(2),commands,boxes,False)
        for t in (0,9,19):
            expected=rectangle_gaps(poses[:,t],forecast_boxes(boxes,(t+1)*.1),course.limits)
            np.testing.assert_allclose(dynamic[:,t],expected)
        self.assertLess(dynamic[0,-1],0.);self.assertGreater(frozen[0,-1],0.)
        boxes[:,6]*=-1
        _,_,away=nav.rollout(np.zeros(3),np.zeros(2),commands,boxes,True)
        self.assertGreater(away[0,-1],dynamic[0,-1])

    def test_stationary_prediction_matches_static_rollout(self):
        course=SimpleNamespace(goal=np.array([4.,0.,0.]),limits=[-3.,7.,-4.,4.])
        nav=ClassicalNavigator(course,'mppi')
        boxes=np.array([[2.,1.,.2,.4,.2,0.,0.,.2]])
        commands=np.ones((2,12,2))*.1
        a=nav.rollout(np.zeros(3),np.zeros(2),commands,boxes,True)
        b=nav.rollout(np.zeros(3),np.zeros(2),commands,boxes,False)
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)


if __name__=='__main__':unittest.main()
