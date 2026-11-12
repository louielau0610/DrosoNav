"""Direction boundaries: legged models retained, direction two uses wheel-leg control."""
import unittest
import numpy as np

from common.go2.base import Go2Base
from common.go2.obstacle_navigation import capability_at, require_legged_calibration
from common.go2.sensory_interface import Proprioception, ProprioConfig, features
from common.go2.target_adapter import BoundedTargetAdapter
from common.go2w.base import Go2WBase


class LeggedBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Go2Base()

    def test_real_legged_model_and_policy_contract(self):
        b = self.base
        self.assertEqual((b.model.nu, b.model.nq, b.model.nv), (12, 19, 18))
        self.assertTrue(all('wheel' not in name for name in b.names))
        b.infer([0., 0., 0.])
        self.assertEqual(b.last_obs.shape, (45,))
        self.assertEqual(b.target_q.shape, (12,))
        self.assertEqual(b.target_v.shape, (12,))

    def test_wheel_base_is_enabled(self):
        b = Go2WBase()
        self.assertEqual((b.model.nu, b.model.nq, b.model.nv), (16, 23, 22))
        b.infer([0., 0., 0.])
        self.assertEqual(b.last_obs.shape, (57,))
        self.assertEqual(b.target_v.shape, (16,))

    def test_direction_two_physical_entries_use_wheels(self):
        from channel_competition import fusion_experiment, joint_experiment, mapping_experiment, state_experiment
        for entry in (fusion_experiment, joint_experiment, mapping_experiment, state_experiment):
            self.assertIs(entry.Go2WBase, Go2WBase)

    def test_efficiency_changes_and_restores_all_leg_actuators(self):
        b = self.base
        b.set_drive_efficiency(.7)
        np.testing.assert_allclose(b.model.actuator_gainprm[b.aids, 0], .7*b.nominal_gain)
        b.set_drive_efficiency(1.)
        np.testing.assert_array_equal(b.model.actuator_gainprm[b.aids, 0], b.nominal_gain)

    def test_leg_target_delay_and_slew(self):
        b = self.base
        config = ProprioConfig(joint_position_std_rad=0., joint_velocity_std_rps=0.,
                               accelerometer_std_mps2=0., gyro_std_rps=0.)
        sensor = Proprioception(0, config)
        previous = b.target_q.copy()
        self.assertIsNone(sensor.sample(b))
        adapter = BoundedTargetAdapter()
        adapter.request(leg=np.ones(12))
        b.target_q, b.target_v = adapter.apply(previous, b.target_v)
        np.testing.assert_allclose(b.target_q-previous, .004)
        packet = sensor.sample(b)
        np.testing.assert_array_equal(packet['joint_target'], previous)
        self.assertNotIn('wheel_target', packet)
        self.assertEqual(packet['dq'].shape, (12,))
        inputs = features([0., 0.], dict(twist=np.zeros(2)), packet, [0., 0.])
        packet.update(true_velocity=999., friction=.001, event='failure')
        np.testing.assert_array_equal(inputs, features([0., 0.], dict(twist=np.zeros(2)), packet, [0., 0.]))

    def test_old_response_table_is_rejected(self):
        row = dict(efficiency=1., forward_mps=.5, left_rps=.5, right_rps=.5, brake_mps2=1., delay_s=.1)
        with self.assertRaisesRegex(ValueError, 'Go2-W'):
            require_legged_calibration([row])
        result = capability_at([dict(row, platform='go2')], 1.)
        self.assertEqual(result['forward_mps'], .5)


if __name__ == '__main__': unittest.main()
