"""Meaningful interface checks; behavioral claims are measured by the demo."""
import unittest
import numpy as np
import torch
from channel_competition.intent.adapter import GeometryIdentity
from channel_competition.intent.models import RateMemory, select_checked


class IntentInterfaceTests(unittest.TestCase):
    def test_candidate_permutation_and_reference_transport(self):
        routes = np.array([[[0, 0], [2, y], [5, y], [7, 0], [8, 0]] for y in (-1.8, 0, 1.8)], dtype=float)
        association = GeometryIdentity([8, 0])
        original, distances = association.associate(routes, np.ones(3))
        permuted, _ = association.associate(routes[[2, 0, 1]], np.ones(3))
        np.testing.assert_array_equal(permuted, original[[2, 0, 1]])
        angle = .7
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        translation = np.array([1., -3.])
        association.transport(rotation, translation)
        corrected, new_distances = association.associate(routes@rotation.T+translation, np.ones(3))
        np.testing.assert_array_equal(corrected, original)
        # Only active rows are geometrical nodes.
        np.testing.assert_allclose(distances[:3, :3], new_distances[:3, :3], atol=1e-6)

    def test_unknown_and_conflict_override_do_not_erase_memory(self):
        score = np.array([[8., 2., 0.], [8., 2., 0.], [8., 2., 0.]])
        checks = np.array([[0, 1, -1], [-1, 1, 1], [0, -1, 0]])
        memory, action, reason = select_checked(score, checks)
        np.testing.assert_array_equal(memory, [0, 0, 0])
        np.testing.assert_array_equal(action, [1, 1, -1])
        self.assertEqual(list(reason), ['unknown', 'conflict', 'unknown'])

    def test_progress_changes_exit_geometry_not_corridor_identity(self):
        association = GeometryIdentity([8, 0])
        original = np.array([[[0, 0], [6.8, 0], [7.3, 0], [7.65, 0], [8, 0]]], dtype=float)
        first, _ = association.associate(original, np.ones(1))
        regenerated = np.array([[[1, 0], [2, y], [5, y], [6.4, 0], [8, 0]] for y in (-1.8, 0, 1.8)], dtype=float)
        current, _ = association.associate(regenerated, np.ones(3))
        self.assertEqual(first[0], current[1])
        self.assertNotEqual(current[0], current[1])
        self.assertNotEqual(current[2], current[1])

    def test_neural_slot_permutation_equivariance(self):
        torch.manual_seed(3)
        model = RateMemory()
        features = torch.rand(1, 12, 8)
        points = torch.randn(1, 12, 2)
        distance = torch.cdist(points, points)
        state = model.initial(1)
        state[:, :, :24] = torch.rand(1, 3, 24)
        permutation = torch.randperm(12)
        indices = torch.cat([permutation, permutation+12, torch.tensor([24])])
        normal, _, _ = model.step(features, state, distance)
        permuted, _, _ = model.step(features[:, permutation], state[:, :, indices],
                                     distance[:, permutation][:, :, permutation])
        torch.testing.assert_close(permuted, normal[:, permutation])

    def test_clock_substeps_preserve_positive_bounds(self):
        model = RateMemory()
        state = model.initial(1)
        features = torch.ones(1, 12, 8)
        distance = torch.ones(1, 12, 12)-torch.eye(12)[None]
        with torch.no_grad():
            for dt in (.1, .13, .07, .21):
                _, state, _ = model.step(features, state, distance, dt)
        self.assertTrue(torch.isfinite(state).all())
        self.assertTrue((state >= 0).all())
        self.assertLessEqual(float(state[:, :, :24].max()), 1.)


if __name__ == '__main__':
    unittest.main()
