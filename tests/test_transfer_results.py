"""Verify the recorded experiment without running inference on test images again."""
import hashlib
import json
import unittest
from pathlib import Path


RESULTS = Path("results/transfer-v1")
WEIGHTS = Path("weights/transfer-v1")


def rank(row):
    return row["macro_f1"], row["glioma_recall"], row["accuracy"]


class TransferResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((RESULTS / "report.json").read_text())
        cls.lock = json.loads((RESULTS / "selection.json").read_text())
        cls.data = json.loads(Path("results/kaggle-v2-comparison.json").read_text())["prepared"]

    def test_selection_matches_validation_and_history(self):
        candidates = self.lock["candidates"]
        self.assertEqual(set(candidates), {"efficientnet_b0", "densenet121", "efficientnet_v2_b0"})
        for name, run in candidates.items():
            history = json.loads((RESULTS / f"{name}.json").read_text())
            self.assertEqual(run["best"], max(history, key=rank))
            self.assertEqual(run["validation"], self.report["validation"][name])
            self.assertEqual(run["manifest"], self.data["checksums"]["manifest.csv"])
            self.assertEqual(run["classes"], self.data["classes"])
        winner = max(candidates, key=lambda name: rank(candidates[name]["validation"]))
        self.assertEqual(self.lock["selected"], winner)
        self.assertEqual(self.report["backbone"], winner)
        self.assertEqual(self.report["checkpoint_sha256"], candidates[winner]["checkpoint_sha256"])

    def test_all_test_images_counted(self):
        test = self.report["test"]
        matrix = test["matrix"]
        self.assertEqual(self.report["splits"], self.data["totals"])
        self.assertEqual(self.report["classes"], self.data["classes"])
        self.assertEqual(test["count"], self.data["totals"]["test"])
        f1s = []
        correct = 0
        for i, name in enumerate(self.report["classes"]):
            actual = sum(matrix[i])
            predicted = sum(row[i] for row in matrix)
            self.assertEqual(actual, self.data["counts"]["test"][name])
            self.assertAlmostEqual(matrix[i][i] / actual, test["per_class"][name]["recall"])
            f1s.append(2 * matrix[i][i] / (actual + predicted))
            correct += matrix[i][i]
        self.assertAlmostEqual(correct / test["count"], test["accuracy"])
        self.assertAlmostEqual(sum(f1s) / len(f1s), test["macro_f1"])

    @unittest.skipUnless(WEIGHTS.is_dir(), "requires locally trained checkpoints")
    def test_local_checkpoints_and_calibration(self):
        for name, run in self.lock["candidates"].items():
            path = WEIGHTS / name / "best.keras"
            with path.open("rb") as stream:
                self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), run["checkpoint_sha256"])
        scoring = json.loads((WEIGHTS / self.lock["selected"] / "scoring.json").read_text())
        self.assertGreater(scoring["temperature"], 0)
        self.assertTrue(0 <= scoring["threshold"] <= 1)
        for key, value in scoring.items():
            self.assertEqual(self.report[key], value)
