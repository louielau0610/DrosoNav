import unittest

import mujoco
import numpy as np

from common.go2.base import Go2Base


class StartAlignmentTests(unittest.TestCase):
    def test_reset_preserves_settled_body_and_matches_declared_task_pose(self):
        base = Go2Base()
        base.prepare(100121, [0.0, 0.0, 0.12])
        base.data.qvel[:6] = [0.21, -0.08, 0.02, 0.1, -0.2, 0.3]
        mujoco.mj_forward(base.model, base.data)
        joints = base.data.qpos[base.qadr].copy()
        joint_speed = base.data.qvel[base.vadr].copy()
        observation = base.observation([0.2, 0.0, 0.1]).copy()
        before = base.measure()
        base.align_start_pose([1.2, -0.3, -0.25])
        after = base.measure()
        np.testing.assert_allclose(
            [after["x_m"], after["y_m"], after["yaw_rad"]], [1.2, -0.3, -0.25], atol=1e-10
        )
        np.testing.assert_allclose(base.data.qpos[base.qadr], joints, atol=1e-10)
        np.testing.assert_allclose(base.data.qvel[base.vadr], joint_speed, atol=1e-8)
        np.testing.assert_allclose(
            [after["vx_mps"], after["vy_mps"]], [before["vx_mps"], before["vy_mps"]], atol=1e-8
        )
        np.testing.assert_allclose(base.observation([0.2, 0.0, 0.1])[3:6], observation[3:6], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
