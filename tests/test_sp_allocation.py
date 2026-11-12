"""Feasible allocation, support redistribution and distinct temporal controls."""
import unittest
import numpy as np

from active_disturbance.sp_allocation import shift_geometry, realize_shift, box_quadratic, allocate_shift
from active_disturbance.sp_role_feedback import RoleFeedback, RoleParameters


class AllocationTests(unittest.TestCase):
    def test_box_solution_satisfies_optimality_and_realizable_targets(self):
        rng = np.random.default_rng(101)
        for _ in range(40):
            activity = rng.uniform(0, 1, (4, 2))
            geometry = shift_geometry(activity, rng.uniform(-1, 1, 4), 1.5, .15)
            matrix = rng.normal(size=(2, 4))
            hessian = np.eye(4)+16*matrix.T@matrix
            linear = rng.normal(0, .04, 4)
            x = box_quadratic(hessian, linear, geometry[3], geometry[4])
            gradient = hessian@x-linear
            # Independent KKT check; interior gradients vanish, bound signs hold.
            residual = x-np.clip(x-gradient, geometry[3], geometry[4])
            np.testing.assert_allclose(residual, 0., atol=1e-9)
            applied = realize_shift(activity, x, geometry)
            np.testing.assert_allclose(np.sum(geometry[0]*(applied-activity), axis=1), x, atol=1e-10)
            self.assertLessEqual(np.max(np.abs(applied-activity)), .15+1e-10)
            self.assertTrue(np.all((applied >= 0)&(applied <= 1)))

    def test_allocator_recruits_support_but_preserves_unloaded_swing(self):
        activity = np.full((4, 2), .5)
        geometry = shift_geometry(activity, np.zeros(4), 1.5, .15)
        contact = np.array([1., 1., 1., 0.])
        requested = np.array([.004, 0., 0., .003])
        shift, residual = allocate_shift(requested, np.zeros(4), contact, np.ones(4),
            np.array([.15, .15, -.15, -.15]), np.zeros(4), geometry, 64.)
        self.assertAlmostEqual(shift[3], requested[3])
        self.assertLess(shift[1], 0.)
        self.assertLess(np.linalg.norm(residual), np.linalg.norm([.004/3, -.004/3]))

    def test_filtered_and_conductance_gates_have_different_release_dynamics(self):
        q = np.zeros((4, 3)); jacobian = np.ones((4, 3)); activity = np.full((4, 2), .5)
        modules = [RoleFeedback('dynamic', RoleParameters(tau=.125)),
                   RoleFeedback('filtered', RoleParameters(tau=.025))]
        for module in modules:
            module.observe(q, q, np.full(4, .8), np.zeros(4), q)
            module.correct(activity, q, jacobian, jacobian, np.zeros(4), 1.5)
        np.testing.assert_allclose(modules[0].h, modules[1].h)
        for module in modules:
            module.observe(q, q, np.full(4, .2), np.zeros(4), q)
            module.correct(activity, q, jacobian, jacobian, np.zeros(4), 1.5)
        self.assertGreater(modules[0].h[0], modules[1].h[0])


if __name__ == '__main__':
    unittest.main()
