import csv
import json
import unittest

import numpy as np

from training.final_data import GRID, OUT, ROOT, SIZE, WEIGHTS, images, load_targets
from training.final_plan import PLAN
from training.final_report import combine, locate, prior, read_member, STAGES
from training.phase5_data import dataset
from training.region_plan import BACKBONES


class FinalRegionTests(unittest.TestCase):
    def test_averages_use_corresponding_stage(self):
        reference = np.eye(4)[[0, 1]]
        preds = {b: {"frozen": np.roll(reference, k, axis=1),
                     "tuned": np.roll(reference, -1, axis=1)}
                 for k, b in enumerate(BACKBONES)}
        out = combine(reference, preds)
        np.testing.assert_allclose(out["frozen320"][0], [1/3, 1/3, 1/3, 0])
        np.testing.assert_allclose(out["tuned320"][0], [0, 0, 0, 1])
        np.testing.assert_allclose(out["multiscale_tuned"][0], [.5, 0, 0, .5])
        for p in out.values():
            np.testing.assert_allclose(p.sum(1), 1.)

    def test_localization_excludes_missing_targets(self):
        masks = np.zeros((4, GRID, GRID))
        masks[:3, 2, 7] = .2
        centers = np.zeros_like(masks, dtype=bool)
        centers[1, 2, 7] = True
        maps = masks.copy()
        maps[2, 1, 3] = 1.
        stats = locate(masks, centers, maps)
        self.assertEqual(stats, dict(count=3, peak_center_inside=1, peak_cell_overlaps=2))

    @unittest.skipUnless((ROOT / "targets.npz").exists(), "requires local scans")
    def test_annotated_cohort(self):
        info, y, fold, groups, _ = dataset()
        meta, masks, centers = load_targets(info, len(y))
        self.assertEqual(len(y), 2919)
        self.assertEqual(len(set(groups)), 594)
        self.assertEqual(images(info, len(y)).shape, (2919, SIZE, SIZE, 1))
        self.assertEqual(masks.shape, (2919, 10, 10))
        self.assertEqual(meta["masks"], 2295)
        self.assertEqual(sum(centers[y == 2].ravel()), 0)
        self.assertFalse(masks[y == 2].any())
        selected = masks.sum((1, 2)) > 0
        np.testing.assert_array_equal(np.bincount(fold[selected]), meta["fold_counts"])
        _, indices = prior(y, fold, info)
        self.assertEqual(len(indices), 82)

    @unittest.skipUnless((OUT / "report.json").exists(), "requires evaluation")
    def test_report(self):
        report = json.loads((OUT / "report.json").read_text())
        self.assertEqual(report["primary"], "tuned320")
        self.assertFalse(report["test_scored"])
        self.assertFalse(report["all_patient_ids_verified"])
        models = report["models"]
        self.assertEqual(models["prior224"]["correct"], 2743)
        for key, r in models.items():
            m = np.asarray(r["matrix"])
            np.testing.assert_array_equal(m.sum(1), [1137, 650, 433, 699])
            self.assertEqual(m.trace(), r["correct"])
            self.assertAlmostEqual(m.trace()/2919, r["accuracy"])
            self.assertAlmostEqual(r["macro_f1"], (2*m.diagonal()/(m.sum(0)+m.sum(1))).mean())
            self.assertEqual(r["false_no_tumor"], m[:, 2].sum()-m[2, 2])
            if key != "prior224":
                pair = r["vs_prior224"]
                self.assertEqual(pair["corrected"]-pair["regressed"], r["correct"]-2743)
        effect = report["fine_tuning_effect"]
        self.assertEqual(effect["corrected"]-effect["regressed"],
                         models["tuned320"]["correct"]-models["frozen320"]["correct"])

    @unittest.skipUnless((WEIGHTS / "oof.npz").exists(), "requires local predictions")
    def test_checkpoints_and_predictions(self):
        info, y, fold, groups, _ = dataset()
        _, masks, centers = load_targets(info, len(y))
        report = json.loads((OUT / "report.json").read_text())
        previous, subset = prior(y, fold, info)
        scores, attention = {}, {}
        for name in BACKBONES:
            logs = json.loads((OUT / f"{name}.json").read_text())
            self.assertTrue(len(logs["layers"]) > 1)
            for row in logs["folds"]:
                self.assertGreater(row["kernel_l2_change"], 0)
                self.assertEqual(len(row["fine_losses"]), PLAN["fine_epochs"])
                self.assertEqual(row["verified"], 12)
            scores[name], attention[name] = read_member(name, y, fold, groups, masks)
        with (ROOT / "review.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(y))
        with np.load(WEIGHTS / "oof.npz") as data:
            np.testing.assert_array_equal(data["fold"], fold)
            np.testing.assert_array_equal(data["y"], y)
            for s in STAGES:
                maps = np.mean([attention[b][s] for b in BACKBONES], axis=0)
                np.testing.assert_allclose(maps, data[s+"_attention"])
                self.assertEqual(locate(masks, centers, maps), report["localization"][s])
            for key, p in combine(previous, scores).items():
                np.testing.assert_allclose(data[key], p)
                pred = p.argmax(1)
                entry = report["models"][key]
                self.assertEqual(sum(pred == y), entry["correct"])
                self.assertEqual(sum(pred[subset] == y[subset]), entry["corrected_82"])
                self.assertEqual([r[key] for r in rows], [report["classes"][i] for i in pred])
