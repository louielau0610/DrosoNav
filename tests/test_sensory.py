"""Boundary tests where leakage would invalidate the research conclusion."""
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from common.go2w.sensory_interface import Proprioception, ProprioConfig, causal_history, features
from transient_persistent.estimator import SensoryControl
from common.go2w.navigation import LocalModule, LocalParameters


class SensoryBoundaryTests(unittest.TestCase):
    def test_history_cannot_see_future(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(50, 4))
        a = causal_history(x)
        x[30:] += 1000.
        b = causal_history(x)
        np.testing.assert_array_equal(a[:30], b[:30])
        np.testing.assert_allclose(a[15, 4:8], x[11:16].mean(axis=0))

    def test_packet_delay_and_command_alignment(self):
        sensors = {"imu_acc": SimpleNamespace(data=np.array([0., 0., 9.8])),
                   "imu_gyro": SimpleNamespace(data=np.zeros(3))}
        data = SimpleNamespace(qpos=np.zeros(16), qvel=np.zeros(16), sensor=sensors.__getitem__)
        base = SimpleNamespace(data=data, qadr=np.arange(16), vadr=np.arange(16),
                               target_v=np.arange(16, dtype=float), last_action=np.zeros(16))
        config = ProprioConfig(joint_position_std_rad=0., joint_velocity_std_rps=0.,
                               accelerometer_std_mps2=0., gyro_std_rps=0.)
        sensor = Proprioception(3, config)
        self.assertIsNone(sensor.sample(base))
        base.target_v[:] = 100.
        base.data.qvel[:] = 20.
        first = sensor.sample(base)
        np.testing.assert_array_equal(first["wheel_target"], [12, 13, 14, 15])
        np.testing.assert_array_equal(first["dq"], np.zeros(16))
        second = sensor.sample(base)
        np.testing.assert_array_equal(second["dq"], np.full(16, 20.))

    def test_feature_boundary_does_not_use_labels_or_truth(self):
        packet = dict(q=np.zeros(12), dq=np.zeros(16), acc=np.zeros(3), gyro=np.zeros(3), wheel_target=np.zeros(4))
        observed = dict(twist=np.array([.1, .2]))
        a = features([.3, .4], observed, packet, [0., 0.])
        packet.update(friction=.01, drive_gain=0., true_velocity=500., contact_slip=999.)
        observed.update(true_velocity=-100., phase="drive_failure")
        b = features([.3, .4], observed, packet, [0., 0.])
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a[:2], [.2, .2])

    def test_zero_modulation_exactly_preserves_shared_control(self):
        # Reject accidental alteration of the common tracker feedforward.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"model.npz"
            np.savez(path, error_history_mean=np.zeros(6), error_history_std=np.ones(6),
                     error_history_coef=np.ones((7, 3)))
            for architecture, original in (("pi", "pi"), ("filter", "no_inhibition"), ("motif", "motif")):
                local = LocalModule(original, LocalParameters())
                wrapped = SensoryControl(architecture+"_error", LocalParameters(), 0., path)
                rng = np.random.default_rng(31)
                for _ in range(80):
                    desired, measured = rng.normal(0., .2, (2, 2))
                    feature = np.zeros(20)
                    feature[:2] = desired-measured
                    a = local.update(desired, measured)
                    b = wrapped.step_feature(desired, measured, feature)
                    np.testing.assert_allclose(a, b, atol=1e-14, rtol=0.)


if __name__ == "__main__":
    unittest.main()
