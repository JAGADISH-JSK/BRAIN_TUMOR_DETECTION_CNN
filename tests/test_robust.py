"""Cross-check the paired results from the same labeled images, without repeating inference."""
import json
import unittest

import numpy as np

from backend.config import CLASS_NAMES
from training.prepare import file_digest
from training.shift import BASE, OUTPUT, PREPARED, RESULTS, breakdown, records


def read(name):
    return json.loads((RESULTS / name).read_text())


class RobustTests(unittest.TestCase):
    def test_baseline_matches_source_counts(self):
        audit = read("baseline.json")
        v1 = json.loads(BASE.read_text())
        for split in ("train", "validation", "test"):
            groups = audit[split].values()
            self.assertEqual(sum(r["count"] for g in groups for r in g.values()), v1["splits"][split])
        for i, label in enumerate(CLASS_NAMES):
            rows = [g[label] for g in audit["test"].values()]
            matrix = v1["test"]["matrix"]
            self.assertEqual(sum(r["correct"] for r in rows), matrix[i][i])
            self.assertEqual(sum(r["predicted_no_tumor"] for r in rows), matrix[i][2])

    def test_selection_and_denominator(self):
        selection = read("selection.json")
        report = read("report.json")
        v1 = json.loads(BASE.read_text())
        self.assertEqual(report["manifest"], v1["manifest"])
        self.assertEqual(report["splits"], v1["splits"])
        self.assertTrue(report["benchmark_reused_for_error_analysis"])
        self.assertFalse(report["patient_independence_verified"])
        for k in ("validation", "manifest", "checkpoint_sha256", "preprocessing", "inference"):
            self.assertEqual(selection[k], report[k])
        history = read("history.json")
        for row in history:
            self.assertAlmostEqual(row["selection_f1"], (row["macro_f1"] + row["stress_f1"]) / 2)
        best = max(history, key=lambda r: (r["selection_f1"], r["glioma_recall"], r["accuracy"]))
        self.assertEqual(selection["best"], best)
        matrix = np.asarray(report["test"]["matrix"])
        self.assertEqual(matrix.sum(), report["splits"]["test"])
        np.testing.assert_array_equal(matrix.sum(1), np.sum(v1["test"]["matrix"], axis=1))
        self.assertAlmostEqual(matrix.trace() / matrix.sum(), report["test"]["accuracy"])
        f1 = 2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))
        self.assertAlmostEqual(f1.mean(), report["test"]["macro_f1"])
        paired = report["comparison"]
        self.assertEqual(paired["corrected"] + paired["both_correct"], matrix.trace())
        self.assertEqual(paired["regressed"] + paired["both_wrong"], matrix.sum() - matrix.trace())
        self.assertEqual(paired["false_no_tumor"], matrix[:, 2].sum() - matrix[2, 2])

    @unittest.skipUnless((PREPARED / "test.csv").exists() and OUTPUT.exists(), "needs local data")
    def test_local_paired_results(self):
        report = read("report.json")
        run = OUTPUT / report["backbone"]
        self.assertEqual(file_digest(run / "best.keras"), report["checkpoint_sha256"])
        for key, value in json.loads((run / "scoring.json").read_text()).items():
            self.assertEqual(value, report[key])
        y, _ = records("test")
        old = np.load(OUTPUT / "baseline.npy")
        new = np.load(OUTPUT / "test_logits.npy").argmax(axis=1)
        self.assertEqual(report["dimensions"], breakdown("test", new))
        self.assertEqual(read("baseline.json")["test"], breakdown("test", old))
        self.assertEqual(report["comparison"]["corrected"], sum((old != y) & (new == y)))
        self.assertEqual(report["comparison"]["regressed"], sum((old == y) & (new != y)))
        self.assertAlmostEqual((new == y).mean(), report["test"]["accuracy"])
