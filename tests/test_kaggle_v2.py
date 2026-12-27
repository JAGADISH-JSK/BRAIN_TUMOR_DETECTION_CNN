import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from training.kaggle_v2 import PREPARED, compare, unpack
from training.prepare import SPLITS, verify


class KaggleComparisonTests(unittest.TestCase):
    def test_count_content_not_filenames(self):
        local = {"Training/glioma/a.jpg": "a", "Testing/notumor/b.jpg": "b"}
        kaggle = {**local, "Training/glioma/another.jpg": "a", "Testing/pituitary/c.jpg": "c"}
        report, differences = compare(local, kaggle)
        self.assertEqual(report["same_path_and_bytes"], 2)
        self.assertEqual(report["extra_exact_copies"], 1)
        self.assertEqual(report["kaggle_only_hashes"], 1)
        self.assertEqual(report["extras_matching_local_class_and_split"], 1)
        self.assertEqual(len(differences), 2)

    def test_detect_changed_content_and_cross_split_labels(self):
        local = {"Training/glioma/a.jpg": "old"}
        kaggle = {"Training/glioma/a.jpg": "new", "Testing/pituitary/b.jpg": "new"}
        report, _ = compare(local, kaggle)
        self.assertEqual(report["same_path_and_bytes"], 0)
        self.assertEqual(report["local_only_hashes"], 1)
        self.assertEqual(report["cross_folder_hashes"], 1)
        self.assertEqual(report["cross_label_hashes"], 1)

    def test_unrecognized_archive_is_not_extracted(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data.zip").write_bytes(b"wrong archive")
            with self.assertRaisesRegex(ValueError, "pinned"):
                unpack(root / "data.zip", root / "images")
            self.assertFalse((root / "images").exists())

    @unittest.skipUnless((PREPARED / "summary.json").is_file(), "requires local Kaggle release")
    def test_release_integrity(self):
        verify(PREPARED)
        summary = json.loads((PREPARED / "summary.json").read_text())
        self.assertEqual(summary["images"], 7200)
        self.assertEqual(sum(summary["excluded"].values()) + sum(summary["totals"].values()), 7200)
        self.assertEqual(set(summary["totals"]), set(SPLITS))
