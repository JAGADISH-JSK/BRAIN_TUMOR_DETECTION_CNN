import csv
import io
import json
import unittest

import numpy as np
from PIL import Image

from training.phase5_data import dataset
from training.phase6_data import enhance
from training.phase6_report import previous
from training.phase7_audit import target_mask
from training.phase7_data import OUT, ROOT, SIZES, WEIGHTS
from training.phase7_report import CONDITIONS, read_scores
from training.prepare import file_digest


class PhaseSevenTests(unittest.TestCase):
    def test_mask_excludes_single_model_success_and_other_classes(self):
        y = np.array([0, 1, 1, 2, 0])
        labels = np.array([[1, 0, 0, 1, 2], [1, 0, 0, 1, 2], [2, 0, 1, 1, 1]])
        selected = target_mask(y, np.eye(4)[labels])
        np.testing.assert_array_equal(selected, [True, True, False, False, False])

    def test_isolated_inputs(self):
        import cv2
        frame = np.zeros((224, 224), np.uint8)
        frame[40:180, 40:180] = np.arange(80, 220, dtype=np.uint8)
        data = io.BytesIO()
        Image.fromarray(frame).save(data, format="PNG")
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        variants = {}
        for name, size in SIZES.items():
            image, ratio = enhance(data.getvalue(), clahe if name == "clahe" else None,
                                   size=size, trim=name == "crop")
            self.assertEqual(image.shape, (size, size))
            self.assertEqual(ratio > 0, name == "crop")
            variants[name] = image
        np.testing.assert_array_equal(variants["control"] == 0, variants["clahe"] == 0)
        self.assertFalse(np.array_equal(variants["control"], variants["clahe"]))
        self.assertGreater(np.count_nonzero(variants["crop"]), np.count_nonzero(variants["control"]))

    @unittest.skipUnless((OUT / "audit.json").exists(), "requires case audit")
    def test_audit(self):
        audit = json.loads((OUT / "audit.json").read_text())
        self.assertEqual(audit["count"], 82)
        self.assertEqual(audit["by_label"], dict(glioma=57, meningioma=25))
        self.assertEqual(sum(audit["figshare_check"].values()), 82)
        hist = audit["group_size_histogram"]
        self.assertEqual(sum(hist.values()), audit["groups"])
        self.assertEqual(sum(int(n)*count for n, count in hist.items()), 82)
        self.assertEqual(audit["labels_changed"], 0)
        for c, total in [("glioma", 1137), ("meningioma", 650)]:
            rows = [data[c] for data in audit["by_source"].values()]
            self.assertEqual(sum(r["total"] for r in rows), total)
            self.assertEqual(sum(r["shared_swaps"] for r in rows), audit["by_label"][c])

    @unittest.skipUnless((OUT / "report.json").exists(), "requires final results")
    def test_metrics(self):
        report = json.loads((OUT / "report.json").read_text())
        self.assertFalse(report["test_scored"])
        self.assertFalse(report["all_patient_ids_verified"])
        self.assertEqual(report["primary"], "phase5_plus_rad")
        rows = report["models"]
        self.assertEqual(rows["phase5"]["correct"], 2644)
        self.assertEqual(rows["phase5"]["corrected_82"], 0)
        for name, row in rows.items():
            matrix = np.array(row["matrix"])
            np.testing.assert_array_equal(matrix.sum(1), [1137, 650, 433, 699])
            self.assertEqual(row["correct"], matrix.trace())
            self.assertAlmostEqual(row["accuracy"], matrix.trace()/2919)
            self.assertEqual(row["false_no_tumor"], matrix[:, 2].sum()-matrix[2, 2])
            self.assertEqual(row["corrected_82"], sum(row["corrected_by_label"].values()))
            self.assertLessEqual(row["corrected_82"]+row["still_swapped_82"], 82)
            for ref in ("control", "phase5"):
                if name == ref or (ref == "control" and name not in CONDITIONS):
                    continue
                pair = row[f"vs_{ref}"]
                self.assertEqual(pair["corrected"]-pair["regressed"], row["correct"]-rows[ref]["correct"])

    @unittest.skipUnless((ROOT / "review_after.csv").exists(), "requires local predictions")
    def test_local_results(self):
        info, y, fold, groups, _ = dataset()
        old = previous(info, fold, y)
        target = target_mask(y, old)
        self.assertEqual(len(set(groups[target])), 44)
        plan = json.loads((OUT / "recipe.json").read_text())
        report = json.loads((OUT / "report.json").read_text())
        for name in SIZES:
            self.assertEqual(file_digest(ROOT / f"{name}.bin"), plan["inputs"]["hashes"][name])
        with (ROOT / "review_after.csv").open(encoding="utf-8") as f:
            review = list(csv.DictReader(f))
        np.testing.assert_array_equal([int(row["index"]) for row in review], np.flatnonzero(target))
        scores = {name: read_scores(name, y, fold) for name in CONDITIONS}
        scores["phase5_plus_rad"] = np.mean([*old, scores["rad"]], axis=0)
        for name, probabilities in scores.items():
            pred = probabilities.argmax(1)
            self.assertEqual(sum(pred == y), report["models"][name]["correct"])
            self.assertEqual(sum(target & (pred == y)), report["models"][name]["corrected_82"])
            self.assertEqual([report["classes"][i] for i in pred[target]], [r[name] for r in review])
            # The ensemble is computed from saved scores and has no separate weights.
            if name in CONDITIONS:
                self.assertTrue(all((WEIGHTS / name / f"fold-{k}.weights.h5").is_file()
                                    for k in range(5)))
