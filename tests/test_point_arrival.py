"""Point arrival accepts one qualifying observation, independent of heading."""
import unittest
import numpy as np
from common.go2w.completion import PointArrival


class PointArrivalTests(unittest.TestCase):
    def test_first_qualifying_observation_arrives_regardless_of_heading(self):
        observer=PointArrival()
        self.assertTrue(observer.update(np.array([.02,0.,2.]),np.zeros(2),np.zeros(3)))
        self.assertEqual(observer.last['completion_blocked'],0)
        self.assertTrue(observer.reached([.02,0.],.01,[0.,0.]))

    def test_distance_and_full_translation_speed_are_both_required(self):
        observer=PointArrival()
        self.assertFalse(observer.update(np.array([.06,0.,0.]),np.zeros(2),np.zeros(3)))
        self.assertEqual(observer.last['completion_blocked'],2)
        # A sideways-moving robot is not stopped just because forward speed is zero.
        observer.velocity[:]=[0.,.10]
        self.assertFalse(observer.update(np.zeros(3),np.array([0.,.10]),np.zeros(3)))
        self.assertEqual(observer.last['completion_blocked'],16)
        self.assertFalse(observer.reached([0.,0.],.10,[0.,0.]))


if __name__=='__main__':unittest.main()
