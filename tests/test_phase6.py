import csv
import io
import json
import unittest

import numpy as np
from PIL import Image

from training.phase5_data import dataset
from training.phase6_data import OUT, ROOT, SIZE, WEIGHTS, enhance, images
from training.phase6_report import describe, previous, scores, variants


class PhaseSixTests(unittest.TestCase):
    @staticmethod
    def prepare(x):
        import cv2
        data = io.BytesIO()
        Image.fromarray(x).save(data, format="PNG")
        return enhance(data.getvalue(), cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)))

    def test_bounded_crop_and_padding(self):
        x = np.zeros((200, 100), np.uint8)
        x[70:130, 30:70] = 128
        out, trimmed = self.prepare(x)
        self.assertEqual(out.shape, (SIZE, SIZE))
        self.assertEqual(out.dtype, np.uint8)
        self.assertAlmostEqual(trimmed, 1 - .76**2)
        self.assertTrue((out[:, :80] == 0).all())
        self.assertGreater(out[SIZE//2, SIZE//2], 0)
        np.testing.assert_array_equal(self.prepare(x)[0], out)
        x[0, 0] = x[-1, -1] = 255
        self.assertEqual(self.prepare(x)[1], 0.)
        with self.assertRaises(ValueError):
            self.prepare(np.zeros_like(x))

    def test_shared_error_is_not_necessarily_unanimous(self):
        y = np.array([0, 0, 0])
        old = np.eye(4)[np.array([[1, 1, 0], [2, 1, 1], [2, 1, 1]])]
        mask, info = describe(y, np.array([1, 2, 3]), np.array(["a", "b", "a"]), old)
        np.testing.assert_array_equal(mask, [True, True, False])
        self.assertEqual(info["unanimous"], 1)
        self.assertEqual(info["by_origin"]["a"]["shared"], 1)

    def test_equal_votes(self):
        old = np.array([[[.4, .5, .1, 0]], [[.1, .1, .8, 0]], [[.4, .6, 0, 0]]])
        preds = variants(old, np.array([[.8, .1, .1, 0]]))
        self.assertEqual(preds["phase5"][0], 1)
        self.assertEqual(preds["equal_four"][0], 0)

    @unittest.skipUnless((OUT / "report.json").exists(), "requires completed run")
    def test_summary(self):
        audit = json.loads((OUT / "errors.json").read_text())
        report = json.loads((OUT / "report.json").read_text())
        self.assertEqual(report["shared"], audit["count"])
        self.assertEqual(report["shared"], 141)
        self.assertEqual(sum(sum(row) for row in audit["matrix"]), 141)
        self.assertFalse(report["test_scored"])
        self.assertFalse(report["all_patient_ids_verified"])
        for name, row in report["models"].items():
            m = np.array(row["matrix"])
            np.testing.assert_array_equal(m.sum(1), [1137, 650, 433, 699])
            self.assertEqual(m.trace(), row["correct"])
            self.assertAlmostEqual(row["accuracy"], m.trace()/2919)
            self.assertAlmostEqual(row["macro_f1"], np.mean(2*m.diagonal()/(m.sum(0)+m.sum(1))))
            self.assertEqual(row["false_no_tumor"], m[:, 2].sum()-m[2, 2])
            if name != "phase5":
                pair = row["vs_phase5"]
                self.assertEqual(pair["corrected"]-pair["regressed"], m.trace()-2644)
                self.assertLessEqual(row["recovered_shared"], pair["corrected"])

    @unittest.skipUnless((WEIGHTS / "oof.npz").exists(), "requires local checkpoints")
    def test_artifacts(self):
        info, y, fold, group, _ = dataset()
        self.assertEqual(len(images(info, len(y))), 2919)
        report = json.loads((OUT / "report.json").read_text())
        old = previous(info, fold, y)
        shared = (old.argmax(2) != y).all(0)
        with (ROOT / "review.csv").open(encoding="utf-8") as f:
            indices = [int(r["index"]) for r in csv.DictReader(f)]
        np.testing.assert_array_equal(indices, np.flatnonzero(shared))
        with np.load(WEIGHTS / "oof.npz") as saved:
            np.testing.assert_array_equal(saved["labels"], y)
            np.testing.assert_array_equal(saved["fold"], fold)
            np.testing.assert_array_equal(saved["shared"], shared)
            for key, pred in variants(old, scores(fold)).items():
                np.testing.assert_array_equal(saved[key], pred)
                self.assertEqual(sum((pred == y) & shared), report["models"][key]["recovered_shared"])
        for k in range(5):
            self.assertTrue(set(group[fold == k]).isdisjoint(group[fold != k]))
            meta = json.loads((OUT / f"fold-{k}.json").read_text())
            self.assertEqual(meta["verified_labels"], 24)
            self.assertEqual(meta["train"], sum(fold != k))
