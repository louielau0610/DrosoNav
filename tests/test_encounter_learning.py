"""Keep extracted motion timing and mirror geometry faithful to source courses."""
import unittest
import numpy as np
from channel_competition.encounter_learning import shift_motion, mirror_case
from common.go2.world import DynamicCourse


class EncounterTests(unittest.TestCase):
    def test_phase_shift_preserves_trajectory_across_wraps(self):
        obj = dict(name='actor', center=[3., .4], half_size=[.2, .3],
            motion=dict(times=[0., 2., 6.], offsets=[[0., 0.], [-1., 2.], [0., 0.]], repeat=True))
        source = DynamicCourse(dict(objects=[obj]))
        for shift in (0., 2., 13.7):
            shifted = DynamicCourse(dict(objects=[shift_motion(obj, shift)]))
            for stamp in np.linspace(0., 17., 41):
                np.testing.assert_allclose(shifted.centers(stamp), source.centers(stamp+shift), atol=1e-12)

    def test_mirror_preserves_motion_and_start_heading(self):
        obj = dict(name='actor', center=[2., 1.], half_size=[.2, .3], yaw=.4,
            motion=dict(times=[0., 2., 4.], offsets=[[0., 0.], [1., -2.], [0., 0.]], repeat=True))
        case = dict(seed=10, extraction={}, spec=dict(name='test', start=[1., .5, .7], goal=[5., .2, .1],
            limits=[-1., 6., -2., 3.], objects=[obj]))
        mirrored = mirror_case(case)
        self.assertEqual(mirrored['spec']['start'], [1., -.5, -.7])
        self.assertEqual(mirrored['spec']['limits'], [-1., 6., -3., 2.])
        a, b = DynamicCourse(case['spec']), DynamicCourse(mirrored['spec'])
        np.testing.assert_allclose(b.centers(1.3), a.centers(1.3)*[1., -1.])


if __name__=='__main__':unittest.main()
