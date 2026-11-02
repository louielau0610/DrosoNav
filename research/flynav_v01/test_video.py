"""Checks for shared image input, units, projection and missing evidence."""
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from research.flynav_v01.data import load_lc4
from research.flynav_v01.vision import VisualEncoder
from research.flynav_v01.projection import ColumnProjector
from research.flynav_v01.pipeline import VideoDualPath

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((Path(__file__).with_name('video_config.json')).read_text())


def texture():
    raw = gaussian_filter(np.random.default_rng(41).normal(size=(128, 128)), 1.5)
    return .15 + .7 * (raw - raw.min()) / np.ptp(raw)


class VideoChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_lc4(ROOT / CONFIG['source_root'])

    def encoder(self):
        return VisualEncoder(CONFIG['image_shape'], **CONFIG['encoder'])

    def test_translation_units_and_reset(self):
        frame = texture()
        moved = shift(frame, (.1, .25), order=3, mode='reflect')
        encoder = self.encoder()
        self.assertFalse(encoder.step(frame, 1 / 30)['ready'])
        result = encoder.step(moved, 1 / 30)
        valid = result['flow_valid'][20:-20, 20:-20]
        self.assertGreater(valid.mean(), .8)
        measured = np.median(result['flow'][20:-20, 20:-20][valid], axis=0)
        np.testing.assert_allclose(measured, [7.5, 3.], atol=1.0)
        encoder.reset()
        self.assertFalse(encoder.step(moved, 1 / 30)['ready'])
        encoder.step(frame, 1 / 30)
        encoder.reset()
        encoder.step(frame, 1 / 60)
        faster = encoder.step(moved, 1 / 60)
        np.testing.assert_allclose(faster['flow'], result['flow'] * 2, equal_nan=True)

    def test_flat_and_darkening_are_not_valid_motion(self):
        encoder = self.encoder()
        flat = np.full((128, 128), .5)
        encoder.step(flat, 1 / 30)
        result = encoder.step(flat, 1 / 30)
        self.assertFalse(result['flow_valid'].any())
        encoder.reset()
        frame = texture()
        encoder.step(frame, 1 / 30)
        result = encoder.step(frame - .1, 1 / 30)
        self.assertLess(result['flow_valid'].mean(), .05)
        self.assertGreater(result['off_contrast'].mean(), 0)

    def test_mask_boundary_excluded_from_flow_and_derivatives(self):
        encoder = self.encoder()
        frame = texture()
        mask = np.indices(frame.shape)[1] >= 64
        encoder.step(frame, 1 / 30, mask)
        result = encoder.step(frame, 1 / 30, mask)
        self.assertFalse(result['flow_valid'][:, :69].any())
        self.assertFalse(result['expansion_valid'][:, :70].any())

    def test_projection_direction_constant_and_missing(self):
        projector = ColumnProjector(self.data, (128, 128), margin=12)
        x = np.broadcast_to(np.arange(128), (128, 128)).astype(float)
        valid = np.ones((128, 128), dtype=bool)
        for side in ('L', 'R'):
            expected = projector.column_x[side]
            np.testing.assert_allclose(projector.project(x, valid, side)['values'], expected)
            np.testing.assert_allclose(projector.project(x * 0 + 2, valid, side)['values'], 2)
            missing = projector.project(x, valid & False, side)
            self.assertFalse(missing['valid'].any())
            self.assertTrue(np.isnan(missing['values']).all())
        self.assertLess(np.corrcoef(self.data['L'].column_q, projector.column_x['L'])[0, 1], -.99)
        self.assertGreater(np.corrcoef(self.data['R'].column_q, projector.column_x['R'])[0, 1], .99)

    def test_shared_frames_reproduce_direct_core(self):
        from research.flynav_v01.network import DualPathNetwork
        pipe = VideoDualPath(self.data, CONFIG)
        frame = texture()
        pipe.step(frame, 1 / 30)
        result = pipe.step(shift(frame, (0., .25), order=3, mode='reflect'), 1 / 30)
        columns = {s: np.nan_to_num(result['projection'][s]['values']) for s in ('L', 'R')}
        direct = DualPathNetwork(self.data, pipe.bank).forward(columns, result['encoder']['flow'],
                                                             result['encoder']['flow_valid'])
        np.testing.assert_allclose(result['features'][result['valid']], direct['features'][result['valid']])
        self.assertEqual(len(result['features']), 13)
        self.assertGreater(sum(result['valid']), 0)

    def test_wholly_missing_side_does_not_become_zero_lc4(self):
        pipe = VideoDualPath(self.data, CONFIG)
        frame = texture()
        mask = np.indices(frame.shape)[1] >= 70
        pipe.step(frame, 1 / 30, mask)
        result = pipe.step(frame, 1 / 30, mask)
        self.assertFalse(result['valid'][:2].any())
        self.assertTrue(np.isnan(result['features'][:2]).all())
        self.assertTrue(np.isnan(result['lc4']['L']['features']).all())

    def test_invalid_frame_or_time_is_rejected(self):
        encoder = self.encoder()
        with self.assertRaises(ValueError):
            encoder.step(np.zeros((128, 128)), 0)
        with self.assertRaises(ValueError):
            encoder.step(np.full((128, 128), 255.), 1 / 30)


if __name__ == '__main__':
    unittest.main()
