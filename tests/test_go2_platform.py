"""Foreign body-policy contract and prevention of wheel/legged data mixing."""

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


if __name__ == "__main__":
    unittest.main()
