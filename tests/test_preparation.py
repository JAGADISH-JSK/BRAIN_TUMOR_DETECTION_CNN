import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from backend.config import CLASS_NAMES
from training.prepare import SPLITS, decode, prepare, verify


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "data"
        rng = np.random.default_rng(2026)
        for split, count in [("Training", 12), ("Testing", 2)]:
            for name in CLASS_NAMES:
                folder = self.source / split / name
                folder.mkdir(parents=True)
                for i in range(count):
                    image = rng.integers(0, 256, size=(64, 48), dtype=np.uint8)
                    Image.fromarray(image).save(folder / f"{i}.png")

    def test_audit_keeps_sources_and_isolates_groups(self):
        train = self.source / "Training/glioma"
        test = self.source / "Testing/glioma/0.png"
        with Image.open(test) as img:
            img.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(train / "mirror.png")
        (train / "duplicate.png").write_bytes((train / "1.png").read_bytes())
        (train / "conflict.png").write_bytes((self.source / "Training/notumor/2.png").read_bytes())
        (train / "Tr-aug-gl_1.png").write_bytes((train / "3.png").read_bytes())
        (train / "bad.jpg").write_bytes(b"broken")
        before = {p: p.read_bytes() for p in self.source.rglob("*") if p.is_file()}
        out = self.root / "prepared"
        prepare(self.source, out, seed=42)
        with (out / "manifest.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(before), len(rows))
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        reasons = {Path(r["path"]).name: r["reason"] for r in rows}
        self.assertEqual(reasons["bad.jpg"], "invalid_image")
        self.assertEqual(reasons["conflict.png"], "conflicting_labels")
        self.assertEqual(reasons["mirror.png"], "matches_test")
        self.assertEqual(reasons["duplicate.png"], "duplicate_or_similar")
        self.assertEqual(reasons["Tr-aug-gl_1.png"], "pre_augmented")
        alias = next(r for r in rows if r["path"] == "Training/glioma/3.png")
        self.assertEqual(alias["reason"], "pre_augmented")
        self.assertEqual(alias["pre_augmented"], "1")
        live = [r for r in rows if r["split"] in SPLITS]
        self.assertEqual(len(live), len({r["group"] for r in live}))
        for split in SPLITS:
            self.assertEqual({r["label"] for r in live if r["split"] == split}, set(CLASS_NAMES))
        with self.assertRaises(FileExistsError):
            prepare(self.source, out, seed=42)
        copy = self.root / "rerun"
        prepare(self.source, copy, seed=42)
        self.assertEqual((out / "summary.json").read_bytes(), (copy / "summary.json").read_bytes())
        with (out / "validation.bin").open("ab") as f:
            f.write(b"oops")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            verify(out)

    def test_image_padding_and_blank_rejection(self):
        src = self.source / "Training/glioma/1.png"
        size, _, rgb = decode(src.read_bytes())
        self.assertEqual(size, (48, 64))
        self.assertEqual(rgb.shape, (224, 224, 3))
        self.assertTrue((rgb[:, :28] == 0).all())
        self.assertGreater(rgb[:, 28:].max(), 0)
        Image.new("L", (64, 64), 0).save(src)
        with self.assertRaisesRegex(ValueError, "blank"):
            decode(src.read_bytes())
