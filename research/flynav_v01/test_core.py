"""Small implementation checks, not evidence for behavioral performance."""
from pathlib import Path
import unittest

import numpy as np

from research.flynav_v01.data import load_lc4
from research.flynav_v01.network import DualPathNetwork, RadialOpponent, lc4_readout


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/spatial_visuomotor_20261028_02/b_01'


def motion_fields():
    yy, xx = np.mgrid[:33, :33]
    displacement = np.stack([xx - 16, yy - 16], axis=-1).astype(float)
    radius = np.linalg.norm(displacement, axis=-1, keepdims=True)
    radial = np.divide(displacement, radius, out=np.zeros_like(displacement), where=radius > 0)
    tangent = np.stack([-radial[..., 1], radial[..., 0]], axis=-1)
    translation = np.broadcast_to([1., 0.], radial.shape).copy()
    return radial, -radial, tangent, translation


class CoreChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_lc4(SOURCE)

    def bank(self):
        return RadialOpponent((33, 33), [[16., 16.]], 3., 12., 1.)

    def test_real_source_axes_and_missing_metadata(self):
        self.assertEqual(self.data['L'].kernel.shape, (71, 867))
        self.assertEqual(self.data['R'].kernel.shape, (55, 875))
        ids = np.concatenate([d.body_ids for d in self.data.values()])
        self.assertEqual(len(np.unique(ids)), 126)
        self.assertEqual(np.count_nonzero(~self.data['L'].valid_viewing_vector), 26)
        self.assertEqual(np.count_nonzero(~self.data['R'].valid_viewing_vector), 38)

    def test_impulse_and_uniform_lc4(self):
        for data in self.data.values():
            z = np.zeros(len(data.column_q))
            z[0] = 1.
            result = lc4_readout(data, z, 'BIO')
            np.testing.assert_allclose(result['activity'], data.kernel[:, 0])
            np.testing.assert_allclose(result['features'], data.kernel[:, 0] @ data.bio)
            uniform = lc4_readout(data, np.ones_like(z), 'BIO')['features']
            np.testing.assert_allclose(uniform, [1., 1.], atol=1e-12)
            np.testing.assert_allclose(lc4_readout(data, z * 0, 'MOMENT')['features'], [0., 0.])

    def test_linear_chain_is_exactly_replaceable(self):
        for data in self.data.values():
            z = 1. + .5 * data.column_q
            direct_filter = data.kernel.T @ data.bio
            np.testing.assert_allclose(lc4_readout(data, z, 'BIO')['features'], z @ direct_filter)

    def test_saved_smooth_and_mean_plus_moment(self):
        for data in self.data.values():
            z = 1. + .5 * data.column_q
            x = data.kernel @ z
            np.testing.assert_allclose(lc4_readout(data, z, 'SMOOTH')['features'], x @ data.smooth)
            np.testing.assert_allclose(lc4_readout(data, z, 'CONSTANT')['features'], [x.mean(), x.mean()])
            np.testing.assert_allclose(lc4_readout(data, z, 'MOMENT')['features'],
                                       [x.mean(), np.dot(x, data.cell_q) / x.sum()])

    def test_radial_motion_and_opponency(self):
        expansion, contraction, rotation, translation = motion_fields()
        bank = self.bank()
        self.assertAlmostEqual(bank.forward(expansion)['opponent'][0], 1.)
        for flow in (contraction, rotation, translation, expansion * 0):
            self.assertAlmostEqual(bank.forward(flow)['opponent'][0], 0.)
        uninhibited = RadialOpponent((33, 33), [[16., 16.]], 3., 12., 0.)
        self.assertGreater(uninhibited.forward(translation)['opponent'][0], .1)
        self.assertAlmostEqual(bank.forward(expansion * 2)['opponent'][0], 2.)

    def test_multiple_centers_preserve_spatial_channels(self):
        bank = RadialOpponent((33, 33), [[16., 16.], [5., 5.]], 3., 5., 1.)
        values = bank.forward(motion_fields()[0])['opponent']
        self.assertEqual(values.shape, (2,))
        self.assertGreater(values[0], values[1])

    def test_asymmetric_visibility_exposes_false_positive(self):
        # This is an expected limitation, not a successful selectivity claim.
        yy, xx = np.mgrid[:33, :33]
        result = self.bank().forward(motion_fields()[3], xx >= 16)
        self.assertGreater(result['opponent'][0], .1)
        self.assertLess(result['support_fraction'][0], 1.)

    def test_missing_flow_is_not_zero_evidence(self):
        bank = self.bank()
        flow = np.full((33, 33, 2), np.nan)
        result = bank.forward(flow, np.zeros((33, 33), dtype=bool))
        self.assertFalse(result['valid'][0])
        self.assertTrue(np.isnan(result['opponent'][0]))
        with self.assertRaises(ValueError):
            bank.forward(flow)

    def test_fusion_and_branch_ablations(self):
        network = DualPathNetwork(self.data, self.bank())
        columns = {side: 1. + .5 * d.column_q for side, d in self.data.items()}
        flow = motion_fields()[0]
        both = network.forward(columns, flow)
        lc4 = network.forward(columns, flow, ablation='lc4_only')
        lplc2 = network.forward(columns, flow, ablation='lplc2_only')
        self.assertEqual(both['features'].shape, (5,))
        np.testing.assert_allclose(lc4['features'][:4], both['features'][:4])
        np.testing.assert_allclose(lplc2['features'][4:], both['features'][4:])
        np.testing.assert_array_equal(lc4['features'][4:], 0)
        np.testing.assert_array_equal(lplc2['features'][:4], 0)
        self.assertFalse(lc4['active_mask'][4])
        for variant in ('BIO', 'SMOOTH', 'MOMENT', 'CONSTANT'):
            self.assertTrue(network.forward(columns, flow, variant=variant)['valid'].all())

    def test_invalid_column_input_is_rejected(self):
        data = self.data['L']
        with self.assertRaises(ValueError):
            lc4_readout(data, np.full(len(data.column_q), np.nan), 'BIO')
        with self.assertRaises(ValueError):
            lc4_readout(data, -np.ones(len(data.column_q)), 'BIO')


if __name__ == '__main__':
    unittest.main()
