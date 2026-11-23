"""Legged platform, start alignment and body-policy contracts."""

import unittest

import mujoco
import numpy as np

from common.go2.base import Go2Base, require_go2_record


class Go2PlatformTests(unittest.TestCase):
    def test_packaged_policy_matches_twelve_leg_joints(self):
        base = Go2Base()
        self.assertEqual((base.model.nq, base.model.nv, base.model.nu), (19, 18, 12))
        self.assertEqual(base.names, base.base_config["joint_names"])
        self.assertEqual(len(base.foot_geoms), 4)
        base.data.qpos[base.qadr] = base.default_q
        mujoco.mj_forward(base.model, base.data)
        base.infer([0.6, 0.0, 0.3])
        base.pd()
        self.assertEqual(base.last_obs.shape, (45,))
        self.assertEqual(base.last_action.shape, (12,))
        self.assertTrue(np.isfinite(base.data.ctrl).all())
        np.testing.assert_array_equal(base.target_v, np.zeros(12))
        base.set_friction(0.8)
        np.testing.assert_allclose(base.model.geom_friction[list(base.foot_geoms), 0], 0.8)

    def test_archived_record_cannot_use_legged_replay(self):
        require_go2_record({"platform": "Go2"})
        with self.assertRaisesRegex(ValueError, "archived runtime"):
            require_go2_record({"platform": "Go2-W"})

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
