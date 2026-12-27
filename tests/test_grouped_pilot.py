import json
import unittest

import numpy as np

from training.audit_sources import REPORT, ROOT, summarize
from training.grouped_pilot import (PILOT, RESULTS, components, development, prior_overlap,
                                    study_rows)
from training.prepare import file_digest


class PilotTests(unittest.TestCase):
    def test_transitive_patient_copy_and_similarity_links(self):
        rows = [dict(patient=p, dup_group=d, study_group="", group=g,
                     pixels_sha256="", sha256="") for p, d, g in [
                         ("a", "1", "i"), ("a", "2", "j"), ("b", "2", "k"),
                         ("", "3", "k"), ("", "4", "l")]]
        groups = components(rows)
        self.assertEqual(len(set(groups[:4])), 1)
        self.assertNotEqual(groups[3], groups[4])

    def test_rejects_aliases_and_cross_split_overlap(self):
        rows = [dict(source=source, split=split, label="glioma", sha=str(i),
                     pixels=str(i), size="10x10") for i, (source, split) in enumerate([
                         ("kaggle", "train"), ("br", "train"), ("br", "test"),
                         ("br", "train"), ("br", "train"), ("br", "train")])]
        data = summarize(rows, [0, 0, 1, 1, 2, 2])
        self.assertEqual(data["br"]["status"],
                         dict(kaggle_overlap=1, split_overlap=2, candidate=1, duplicate=1))

    def test_published_counts(self):
        audit = json.loads(REPORT.read_text())
        info = json.loads((RESULTS / "groups.json").read_text())
        for source in audit["sources"].values():
            self.assertEqual(source["images"], sum(source["counts"].values()))
            self.assertEqual(source["images"], sum(source["status"].values()))
        self.assertEqual(audit["sources"]["br"]["potential_by_split"]["train"], info["external_train"])
        self.assertEqual(info["kaggle_development"], sum(sum(f.values()) for f in info["folds"]))
        comparison = json.loads((RESULTS / "comparison.json").read_text())
        self.assertFalse(comparison["test_scored"])
        for key in ("kaggle", "with_brtcmi", "source_aware"):
            row = comparison[key]
            self.assertEqual(row["count"], info["kaggle_development"])
            self.assertEqual(row["correct"], np.trace(row["matrix"]))
            self.assertAlmostEqual(row["accuracy"], row["correct"] / row["count"])
            np.testing.assert_array_equal(np.sum([f["matrix"] for f in row["folds"]], axis=0),
                                          row["matrix"])
            self.assertEqual(sum(v["correct"] for v in row["by_source"].values()), row["correct"])
            if key != "kaggle":
                paired = row["paired"]
                self.assertEqual(row["correct"] - comparison["kaggle"]["correct"],
                                 paired["corrected"] - paired["regressed"])

    @unittest.skipUnless((PILOT / "development.json").is_file(), "requires local pilot data")
    def test_no_reserved_images_or_group_overlap(self):
        info = json.loads((RESULTS / "groups.json").read_text())
        rows = study_rows()
        self.assertEqual(prior_overlap(rows), info["prior_overlap"])
        self.assertEqual(file_digest(PILOT / "development.json"), info["manifest"])
        manifest = json.loads((PILOT / "development.json").read_text())
        self.assertEqual(development(rows), [r for r in manifest if r["source"] == "kaggle"])
        allowed = {r["sha"] for r in json.loads((ROOT / "audit.json").read_text())
                   if r["source"] == "br" and r["split"] == "train" and r["status"] == "candidate"}
        self.assertEqual({r["sha"] for r in manifest if r["source"] == "br"}, allowed)
        folds = {r["path"]: r["fold"] for r in manifest if r["source"] == "kaggle"}
        for key in ("patient", "dup_group", "study_group", "group", "sha256", "pixels_sha256"):
            used = {}
            for r in rows:
                if not r[key]:
                    continue
                f = -2 if r["grouped"] == "test" else folds.get(r["path"])
                if f is not None:
                    self.assertEqual(used.setdefault(r[key], f), f)
