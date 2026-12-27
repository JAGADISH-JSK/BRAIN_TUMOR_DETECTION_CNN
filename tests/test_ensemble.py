"""Check fixed ensemble math, fold alignment and reproducibility of recorded metrics."""
import json
import unittest

import numpy as np
from scipy.special import softmax

from training.ensemble_report import (CONV, DENSE, EFF, OUTPUT, PREVIOUS, PRIMARY, REPORTS,
                                      ROUTED, combine, predict)
from training.phase5_data import dataset


class EnsembleTests(unittest.TestCase):
    def test_equal_probability_voting(self):
        # Distinguish probability averaging from logit averaging.
        a = np.array([[10., 0., 0., 0.]])
        b = np.array([[0., 3., 0., 0.]])
        c = np.array([[0., 3., 0., 0.]])
        pair = np.array([[0., 4.]])
        predictions = combine(a, b, c, pair, .4)
        self.assertEqual(predictions[PRIMARY][0], 1)
        self.assertEqual((a+b+c).argmax(1)[0], 0)
        other = combine(a+6, b-100, c+40, pair, .4)
        np.testing.assert_array_equal(predictions[PRIMARY], other[PRIMARY])

    def test_specialist_only_changes_subtypes(self):
        x = np.eye(4)*.4
        binary = np.array([[0., 5.], [5., 0.], [0., 10.], [10., 0.]])
        preds = combine(x, x, x, binary, .4)
        np.testing.assert_array_equal(preds[PRIMARY], np.arange(4))
        np.testing.assert_array_equal(preds[ROUTED], [1, 0, 2, 3])
        for bad in (x[:-1], x[:, :3], x * np.nan):
            with self.assertRaises(ValueError):
                combine(x, x, bad, binary, .4)

    @unittest.skipUnless((REPORTS / "report.json").is_file(), "requires completed experiment")
    def test_report_counts(self):
        report = json.loads((REPORTS / "report.json").read_text())
        self.assertFalse(report["test_scored"])
        self.assertFalse(report["patient_ids_complete"])
        self.assertEqual(report["primary"], PRIMARY)
        self.assertEqual(sum(report["correct_backbone_count"]), 2919)
        models = report["models"]
        self.assertEqual(models[PREVIOUS]["correct"], 2590)
        for key, row in models.items():
            matrix = np.array(row["matrix"])
            self.assertEqual(matrix.sum(), 2919)
            np.testing.assert_array_equal(matrix.sum(1), [1137, 650, 433, 699])
            self.assertEqual(len(row["fold_accuracy"]), 5)
            self.assertAlmostEqual(row["accuracy"], matrix.trace()/matrix.sum())
            self.assertAlmostEqual(row["macro_f1"], np.mean(2*matrix.diagonal() /
                                                           (matrix.sum(1)+matrix.sum(0))))
            self.assertEqual(row["false_no_tumor"], matrix[:, 2].sum()-matrix[2, 2])
            if key != PREVIOUS:
                pair = row[f"vs_{PREVIOUS}"]
                self.assertEqual(row["correct"]-2590, pair["corrected"]-pair["regressed"])
        self.assertEqual(models[PRIMARY]["false_no_tumor"], models[ROUTED]["false_no_tumor"])

    @unittest.skipUnless((OUTPUT / "oof.npz").exists(), "requires local fold checkpoints")
    def test_saved_out_of_fold_predictions(self):
        info, y, folds, _, _ = dataset()
        recipe = json.loads((REPORTS / "recipe.json").read_text())
        self.assertEqual(info["manifest"], recipe["manifest"])
        preds = predict(folds, recipe)
        with np.load(OUTPUT / "oof.npz") as saved:
            np.testing.assert_array_equal(y, saved["labels"])
            np.testing.assert_array_equal(folds, saved["fold"])
            for name, p in preds.items():
                np.testing.assert_array_equal(p, saved[name])
        for k in range(5):
            ids = np.flatnonzero(folds == k)
            votes = []
            for name in (DENSE, EFF, CONV):
                root = OUTPUT.parent if name == DENSE else OUTPUT/name
                with np.load(root / f"fold-{k}" / "scores.npz") as data:
                    np.testing.assert_array_equal(data["indices"], ids)
                    votes.append(softmax(data["primary"].astype("float64"), axis=1))
            np.testing.assert_array_equal(preds[PRIMARY][ids], np.sum(votes, 0).argmax(1))
