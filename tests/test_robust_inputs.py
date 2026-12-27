"""Synthetic checks for the retraining and inference transforms."""
import unittest

import numpy as np
import tensorflow as tf

from training.robust import factors, normalize, predict_logits, transform


class RobustInputTests(unittest.TestCase):
    def test_intensity_and_augmentation(self):
        gray = np.arange(224, dtype="uint8")[None, None, :, None] // 2
        rgb = np.broadcast_to(gray, (1, 224, 224, 3))
        normalized = normalize(np.concatenate([rgb, 2 * rgb, rgb * 0]))
        np.testing.assert_allclose(normalized[0], normalized[1], atol=1e-5)
        self.assertEqual(float(tf.reduce_max(normalized[2])), 0.)
        seed = tf.constant([42, 1])
        x = transform(normalized, seed)
        self.assertEqual(x.shape, (3, 224, 224, 1))
        self.assertTrue(np.isfinite(x.numpy()).all())
        self.assertTrue(float(tf.reduce_min(x)) >= 0 and float(tf.reduce_max(x)) <= 1)
        np.testing.assert_allclose(x, transform(normalized, seed), atol=1e-5)
        self.assertFalse(np.allclose(x, transform(normalized, seed + 1)))

    def test_format_weights_preserve_class_total(self):
        y = np.repeat(np.arange(4), [16, 9, 4, 1])
        standard = np.ones(len(y), dtype=bool)
        standard[0] = False
        w = factors(y, standard)
        self.assertAlmostEqual(float(w.mean()), 1., places=6)
        self.assertGreater(w[0], w[1])
        self.assertLessEqual(w[0] / w[1], 3)
        totals = np.bincount(y, weights=w)
        np.testing.assert_allclose(totals / totals[-1], [4, 3, 2, 1], rtol=1e-5)

    def test_prediction_averages_both_orientations(self):
        def score_left(x, training):
            self.assertFalse(training)
            return x[:, 10, 0, :]

        x = np.zeros((1, 224, 224, 3), dtype="uint8")
        x[:, :, 112:] = 180
        forward = predict_logits(score_left, x, flip=False)
        backward = predict_logits(score_left, x[:, :, ::-1], flip=False)
        self.assertFalse(np.allclose(forward, backward))
        np.testing.assert_allclose(predict_logits(score_left, x), (forward + backward) / 2)
