"""Task feasibility and causal-state invariants for continuous coordination."""
import unittest
import numpy as np

from common.go2w.coordination_task import Workspace, WorldEvents, route, rectangle, polygon_clearance
from transient_persistent.control import Coordinator, Parameters
from common.go2w.navigation import COMMAND_LOW, COMMAND_HIGH


def packet():
    return dict(dq=np.zeros(16), wheel_target=np.zeros(4))


class ContinuousCoordinationTests(unittest.TestCase):
    def test_duration_advances_while_reference_waits(self):
        spec = dict(mu=.7, events=[dict(kind="drive", onset=4., duration=2., value=.5)])
        world = WorldEvents(spec)
        self.assertEqual(world.update(4., 10.)[1], .5)
        self.assertEqual(world.update(4., 11.9)[1], .5)
        self.assertEqual(world.update(4., 12.)[1], 1.)

    def test_reference_is_feasible_for_nominal_and_mirrored_geometry(self):
        for name, spec in {"nominal": {}, "mirror": {"mirror": -1}}.items():
            poses, twists, phases = route(spec)
            self.assertEqual(set(p for p in phases if p.startswith("stop")), {"stop1", "stop2"})
            world = Workspace(spec)
            self.assertGreater(min(world.clearance(p) for p in poses[::5]), .05, name)
            self.assertTrue((twists[:, 0] < 0).any())
            for phase in ("stop1", "stop2"):
                ids = [i for i, p in enumerate(phases) if p == phase]
                np.testing.assert_allclose(poses[ids], np.tile(poses[ids[0]], (len(ids), 1)))

    def test_clearance_distinguishes_contact_from_space(self):
        robot = rectangle([0, 0], [.5, .25], 0.)
        wall = rectangle([1, 0], [.1, 1.], 0.)
        self.assertAlmostEqual(polygon_clearance(robot, wall), .4)
        wall = rectangle([.55, 0], [.1, 1.], 0.)
        self.assertLess(polygon_clearance(robot, wall), 0.)

    def test_reverse_time_scaling_preserves_spatial_task(self):
        original={}
        slowed=dict(original,reverse_time_scale=1.5)
        a,_,_=route(original);b,twists,_=route(slowed)
        for before,after in ((9.,9.),(12.,12.),(16.,18.),(18.,21.),(24.,27.),(27.,30.)):
            np.testing.assert_allclose(a[round(before/.02)],b[round(after/.02)],atol=1e-10)
        for x,y in zip(Workspace(original).polygons,Workspace(slowed).polygons):
            np.testing.assert_allclose(x,y,atol=1e-10)
        self.assertAlmostEqual(twists[round(13/.02),0],-.2/1.5)

    def test_memory_intervention_leaves_other_state_intact(self):
        c = Coordinator("motif")
        for _ in range(100):
            c.update(np.array([.4, .2]), np.array([.25, .1]), packet())
        self.assertGreater(c.x.max(), .1)
        saved = [c.filtered.copy(), c.innovation.copy(), c.previous_u.copy(), c.theta.copy(), c.covariance.copy()]
        c.reset_memory()
        self.assertEqual(c.x.sum(), 0.)
        for a, b in zip(saved, [c.filtered, c.innovation, c.previous_u, c.theta, c.covariance]):
            np.testing.assert_array_equal(a, b)

    def test_bounded_commands_with_reversal_and_healthy_restoration(self):
        for method in Coordinator.methods:
            c = Coordinator(method)
            for k in range(160):
                desired = np.array([.6 if k < 80 else -.2, .7*np.sin(k*.1)])
                measured = np.array([-.1 if k < 90 else .7, .8*np.cos(k*.07)])
                command = c.update(desired, measured, packet())
                self.assertTrue(np.isfinite(command).all())
                self.assertTrue((command >= COMMAND_LOW-1e-12).all())
                self.assertTrue((command <= COMMAND_HIGH+1e-12).all())
                self.assertTrue(np.isfinite(c.state()).all())


if __name__ == "__main__": unittest.main()
