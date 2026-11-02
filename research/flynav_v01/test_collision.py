"""Focused checks for independent geometry, split boundaries and evaluation."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np

from research.flynav_v01.collision_scenes import contact_time, label_scene, make_scenes, render_scene
from research.flynav_v01.collision_test import (average_precision, choose_threshold, extract_scene,
                                               fit_head, metrics, predict, summarize)
from research.flynav_v01.data import load_lc4
from research.flynav_v01.pipeline import VideoDualPath

MODULE = Path(__file__).resolve().parent
ROOT = MODULE.parents[1]


class CollisionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((MODULE / 'collision_config.json').read_text(encoding='utf-8'))

    def test_continuous_contacts(self):
        self.assertAlmostEqual(contact_time([0, 0, 2], [0, 0, -1], .5, 2), 1.5)
        self.assertAlmostEqual(contact_time([.5, 0, 2], [0, 0, -1], .5, 2), 2.)
        for p, v, horizon in [([.6, 0, 2], [0, 0, -1], 3), ([0, 0, 2], [0, 0, 1], 3),
                               ([0, 0, 2], [0, 0, 0], 3), ([0, 0, 2], [0, 0, -1], 1)]:
            self.assertTrue(np.isinf(contact_time(p, v, .5, horizon)))

    def test_group_splits_and_independent_labels(self):
        scenes = make_scenes(self.config)
        self.assertEqual(len(scenes), 320)
        for group in {s['group'] for s in scenes}:
            pair = [s for s in scenes if s['group'] == group]
            self.assertEqual(len({s['split'] for s in pair}), 1)
            self.assertEqual({label_scene(s, self.config)[0] for s in pair}, {0, 1})
            for scene in pair:
                if scene['label']:
                    self.assertGreater(scene['contact_seconds'], 0.)

    def test_perspective_growth_and_depth_occlusion(self):
        scene = dict(condition='low_texture', texture_seed=1, objects=[
            dict(position=[0, 0, 2], velocity=[0, 0, -.5], radius=.3, phase=[0, 0, 0])])
        frames = list(render_scene(scene, self.config, (128, 128)))
        self.assertGreater((frames[-1] < .4).sum(), (frames[0] < .4).sum())
        front = dict(position=[0, 0, 1], velocity=[0, 0, 0], radius=.4, phase=[1, 2, 3])
        scene['objects'].insert(0, front)
        occluded = next(render_scene(scene, self.config, (128, 128)))
        scene['objects'] = [front]
        np.testing.assert_array_equal(occluded, next(render_scene(scene, self.config, (128, 128))))

    def test_metric_ties_and_threshold(self):
        y = np.array([0, 1, 0, 1])
        self.assertEqual(average_precision(y, [.5] * 4), .5)
        self.assertEqual(average_precision(y, [0, 1, 0, 1]), 1.)
        self.assertAlmostEqual(average_precision(y, [1, 0, 1, 0]), .5)
        available = np.array([True, True, True, False])
        score = np.array([.1, .8, .2, .9])
        threshold = choose_threshold(y, score, available, .1)
        result = metrics(y, score, available, threshold)
        self.assertEqual((result['recall'], result['fpr'], result['positive_abstentions']), (.5, 0., 1))

    def test_train_only_preprocessing_and_unknown(self):
        x = np.array([[0., np.nan], [.1, np.nan], [.9, np.nan], [1., np.nan]])
        head = fit_head(x, np.array([0, 0, 1, 1]), .01)
        original = head['median'].copy()
        self.assertLess(predict(head, x)[0], predict(head, x)[-1])
        self.assertTrue(np.isfinite(predict(head, [[100., np.nan]])).all())
        np.testing.assert_array_equal(head['median'], original)
        x, available = summarize(np.full((3, 2), np.nan), np.zeros((3, 2), bool))
        self.assertFalse(available)
        self.assertTrue(np.isnan(x[:4]).all())

    def test_image_pipeline_does_not_consume_label(self):
        video = json.loads((MODULE / 'video_config.json').read_text(encoding='utf-8'))
        data = load_lc4(ROOT / video['source_root'])
        pipe = VideoDualPath(data, video)
        scene = make_scenes(self.config)[0]
        features, available, _, _ = extract_scene(scene, self.config, pipe)
        altered = copy.deepcopy(scene)
        altered.update(label=1 - scene['label'], contact_seconds=-100)
        other, _, _, _ = extract_scene(altered, self.config, pipe)
        self.assertEqual(features['BIO+LPLC2'].shape, (65,))
        self.assertEqual(features['DIRECT-flow'].shape, (60,))
        for key in features:
            np.testing.assert_allclose(features[key], other[key], equal_nan=True)


if __name__ == '__main__':
    unittest.main()
