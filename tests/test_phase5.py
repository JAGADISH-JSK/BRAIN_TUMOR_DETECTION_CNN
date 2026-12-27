import json
import unittest

import numpy as np

from training.grouped_pilot import FOLDS
from training.phase5_data import RESULTS, WEIGHTS, dataset
from training.phase5_report import route, paired
from training.prepare import file_digest


class PhaseFiveTests(unittest.TestCase):
    def test_specialist_scope(self):
        primary = np.eye(4, dtype=float)
        binary = np.array([[0, 4], [4, 0], [0, 10], [10, 0]])
        np.testing.assert_array_equal(route(primary, binary, .4), [1, 0, 2, 3])
        np.testing.assert_array_equal(route(primary, binary, 0.), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            route(primary, binary[:-1], .4)
        with self.assertRaises(ValueError):
            route(primary, binary * np.nan, .4)

    def test_component_resampling(self):
        y = np.array([0, 0, 1, 1])
        before = np.array([0, 1, 1, 0])
        after = np.array([1, 0, 1, 1])
        stats = paired(y, before, after, np.zeros(4, dtype=int))
        self.assertEqual(stats["corrected"], 2)
        self.assertEqual(stats["regressed"], 1)
        self.assertEqual(stats["grouped_bootstrap_95_pp"], [25., 25.])

    @unittest.skipUnless((RESULTS / "report.json").exists(), "requires completed run")
    def test_report(self):
        report = json.loads((RESULTS / "report.json").read_text())
        self.assertFalse(report["test_scored"])
        self.assertFalse(report["all_patient_ids_verified"])
        for name in ("baseline", "finetuned", "combined"):
            row = report[name]
            m = np.array(row["matrix"])
            self.assertEqual(m.sum(), 2919)
            self.assertEqual(row["correct"], m.trace())
            self.assertEqual(row["false_no_tumor"], m[:, 2].sum() - m[2, 2])
            self.assertAlmostEqual(row["accuracy"], m.trace()/m.sum())
            self.assertAlmostEqual(row["macro_f1"], (2*m.diagonal()/(m.sum(0)+m.sum(1))).mean())
            self.assertEqual(sum(s["correct"] for s in row["sources"].values()), row["correct"])
            if name != "baseline":
                change = row["vs_baseline"]
                self.assertEqual(row["correct"] - report["baseline"]["correct"],
                                 change["corrected"] - change["regressed"])
        self.assertEqual(report["combined"]["false_no_tumor"], report["finetuned"]["false_no_tumor"])

    @unittest.skipUnless((RESULTS / "report.json").exists() and WEIGHTS.is_dir(),
                         "requires local checkpoints")
    def test_complete_out_of_fold_predictions(self):
        info, y, fold, group, _ = dataset()
        report = json.loads((RESULTS / "report.json").read_text())
        plan = json.loads((RESULTS / "recipe.json").read_text())
        self.assertEqual(report["manifest"], info["manifest"])
        seen = np.zeros(len(y), dtype=int)
        correct = 0
        for k in range(FOLDS):
            run = WEIGHTS / f"fold-{k}"
            record = json.loads((RESULTS / f"fold-{k}.json").read_text())
            self.assertEqual(record["pair_train"], sum((fold != k) & (y < 2)))
            self.assertTrue(set(group[fold != k]).isdisjoint(group[fold == k]))
            for filename, sha in record["files"].items():
                self.assertEqual(file_digest(run / filename), sha)
            with np.load(run / "scores.npz") as data:
                idx = data["indices"]
                np.testing.assert_array_equal(idx, np.flatnonzero(fold == k))
                seen[idx] += 1
                pred = route(data["primary"], data["binary"], plan["specialist_weight"])
                correct += sum(pred == y[idx])
        self.assertTrue((seen == 1).all())
        self.assertEqual(correct, report["combined"]["correct"])
