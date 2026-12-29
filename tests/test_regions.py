import csv
import json
import unittest

import numpy as np

from training.phase5_data import dataset
from training.region_masks import align, orient, MIN_CORR, MIN_GAP
from training.region_plan import BACKBONES, CONTROL, SPLITS, PLAN, partition, targets
from training.region_report import combine, inner_scores, learn_weights, load_models, localization
from training.region_sources import OUT, ROOT, WEIGHTS


class RegionTests(unittest.TestCase):
    def test_transform_and_ambiguity(self):
        rng = np.random.default_rng(2)
        image = rng.uniform(size=(96, 96))
        for t in range(8):
            code, corr, gap = align(image, orient(image, t))
            self.assertEqual(code, t)
            self.assertGreater(corr, MIN_CORR)
            self.assertGreater(gap, MIN_GAP)
        _, _, gap = align(image+image[:, ::-1], image+image[:, ::-1])
        self.assertLess(gap, MIN_GAP)

    def test_groups(self):
        fold = np.repeat(np.arange(5), 2)
        groups = fold.copy()
        for held in SPLITS:
            train, valid = partition(fold, groups, held)
            self.assertEqual(set(fold[valid]), set(held))
            self.assertTrue(set(groups[train]).isdisjoint(groups[valid]))
        groups[-1] = 0
        with self.assertRaises(ValueError):
            partition(fold, groups, (0,))

    def test_weight_learning(self):
        good = np.array([[.98, .02], [.05, .95], [.98, .02]])
        probs = np.stack([good, 1-good, .5*np.ones_like(good)])
        weights = learn_weights(probs, np.array([0, 1, 0]), .01)
        self.assertAlmostEqual(weights.sum(), 1.)
        self.assertTrue((weights >= 0).all())
        self.assertGreater(weights[0], .95)
        with self.assertRaises(ValueError):
            learn_weights(probs*10, np.array([0, 1, 0]), .01)

    def test_outer_fold_excluded_from_fitting(self):
        n = 20
        fold = np.repeat(np.arange(5), 4)
        rng = np.random.default_rng(7)
        y = np.tile(np.arange(4), 5)
        records = {}
        for held in SPLITS:
            ids = np.flatnonzero(np.isin(fold, held))
            for name in BACKBONES:
                scores = rng.dirichlet(np.ones(4), size=len(ids))
                records[name, held] = ids, scores, np.full((len(ids), 7, 7), 1/49)
        models, _, w = combine(y, fold, records, PLAN)
        for k in range(5):
            changed = y.copy()
            changed[fold == k] = (y[fold == k]+1) % 4
            pred, _, now = combine(changed, fold, records, PLAN)
            np.testing.assert_allclose(now[k], w[k])
            np.testing.assert_allclose(pred["weighted"][fold == k], models["weighted"][fold == k])
            self.assertEqual(inner_scores(k, fold, records).shape, (3, n-4, 4))

    def test_unmasked_slices_not_counted(self):
        areas = np.zeros((3, 7, 7))
        centers = np.zeros_like(areas, dtype=bool)
        areas[:2, 3, 3] = .5
        centers[0, 3, 3] = True
        results = localization(areas, centers, areas)
        self.assertEqual(results["count"], 2)
        self.assertEqual(results["peak_cell_overlaps"], 2)
        self.assertEqual(results["peak_center_inside"], 1)

    @unittest.skipUnless((OUT / "report.json").exists(), "requires report")
    def test_report(self):
        report = json.loads((OUT / "report.json").read_text())
        rows = report["models"]
        self.assertEqual(rows["prior"]["correct"], 2648)
        self.assertEqual(report["primary"], PLAN["primary"])
        self.assertFalse(report["test_scored"])
        self.assertFalse(report["all_patient_ids_verified"])
        weights = np.asarray(report["weights"])
        self.assertTrue((weights >= 0).all())
        np.testing.assert_allclose(weights.sum(1), 1.)
        for key, before, after in [("supervision_effect", CONTROL, BACKBONES[0]),
                                   ("weighting_effect", "equal", "weighted"),
                                   ("weighting_effect_in_blend", "prior_plus_equal", "prior_plus_weighted")]:
            pair = report[key]
            self.assertEqual(pair["corrected"] - pair["regressed"],
                             rows[after]["correct"] - rows[before]["correct"])
        for key in ("dense_localization", "control_localization", "localization"):
            loc = report[key]
            self.assertLessEqual(loc["peak_center_inside"], loc["peak_cell_overlaps"])
            self.assertLessEqual(loc["peak_cell_overlaps"], loc["count"])
        for name, row in rows.items():
            m = np.asarray(row["matrix"])
            np.testing.assert_array_equal(m.sum(1), [1137, 650, 433, 699])
            self.assertEqual(row["correct"], m.trace())
            self.assertAlmostEqual(row["accuracy"], m.trace()/2919)
            self.assertAlmostEqual(row["macro_f1"], np.mean(2*m.diagonal()/(m.sum(0)+m.sum(1))))
            self.assertEqual(row["false_no_tumor"], m[:, 2].sum()-m[2, 2])
            if name != "prior":
                pair = row["vs_prior"]
                self.assertEqual(pair["corrected"]-pair["regressed"], m.trace()-2648)

    @unittest.skipUnless((WEIGHTS / "oof.npz").exists(), "requires local training artifacts")
    def test_reproduce_predictions(self):
        info, y, fold, groups, _ = dataset()
        meta, masks, centers = targets(info, len(y))
        self.assertEqual(meta["masks"] + sum(meta["rejected"].values()), 2300)
        self.assertFalse(masks[y == 2].any())
        records = load_models(y, fold, groups, masks)
        scores, maps, weights = combine(y, fold, records, PLAN)
        report = json.loads((OUT / "report.json").read_text())
        np.testing.assert_allclose(weights, report["weights"], atol=1e-6)
        self.assertEqual(localization(masks, centers, maps), report["localization"])
        with (ROOT / "review_after.csv").open(encoding="utf-8") as f:
            cases = list(csv.DictReader(f))
        self.assertEqual(len(cases), 82)
        with np.load(WEIGHTS / "oof.npz") as data:
            np.testing.assert_array_equal(data["fold"], fold)
            np.testing.assert_array_equal(data["y"], y)
            np.testing.assert_allclose(data["attention"], maps, atol=1e-6)
            for key, p in scores.items():
                np.testing.assert_allclose(data[key], p, atol=1e-6)
            for k in range(5):
                idx, ctrl, _ = records[CONTROL, (k,)]
                np.testing.assert_allclose(data[CONTROL][idx], ctrl)
                ref = np.average([data[b][idx] for b in BACKBONES], axis=0, weights=weights[k])
                np.testing.assert_allclose(data["weighted"][idx], ref, atol=1e-6)
            for key, row in report["models"].items():
                pred = data[key].argmax(1)
                self.assertEqual(int(sum(pred == y)), row["correct"])
                self.assertEqual(sum(r[key] == r["label"] for r in cases), row["corrected_82"])
            np.testing.assert_allclose(data["prior_plus_weighted"],
                                       .75*data["prior"]+.25*data["weighted"])
