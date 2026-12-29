"""Verify 320 px development inputs, then regenerate attention targets from source masks."""
import json
from pathlib import Path

import numpy as np

from training.phase5_data import dataset
from training.phase7_data import ROOT as INPUTS, OUT as PHASE7
from training.prepare import file_digest
from training.region_masks import prepare
from training.region_plan import targets

ROOT = Path("prepared/final-regions")
OUT = Path("results/final-regions")
WEIGHTS = Path("weights/final-regions")
SIZE = 320
GRID = SIZE // 32


def images(info, n):
    meta = json.loads((PHASE7 / "recipe.json").read_text())["inputs"]
    path = INPUTS / "resolution.bin"
    if (meta["manifest"] != info["manifest"] or meta["count"] != n or
            meta["sizes"]["resolution"] != SIZE or path.stat().st_size != n*SIZE*SIZE
            or file_digest(path) != meta["hashes"]["resolution"]):
        raise ValueError("Development image mismatch")
    return np.memmap(path, dtype="uint8", mode="r", shape=(n, SIZE, SIZE, 1))


def load_targets(info, n):
    prior, old, _ = targets(info, n)
    meta = json.loads((OUT / "masks.json").read_text())
    if (meta["manifest"] != info["manifest"] or meta["grid"] != GRID or
            meta["sha256"] != file_digest(ROOT / "targets.npz") or meta["masks"] != prior["masks"]):
        raise ValueError("Annotation mismatch")
    with np.load(ROOT / "targets.npz") as data:
        masks, centers = data["masks"], data["centers"]
    if (masks.shape != (n, GRID, GRID) or centers.shape != masks.shape or
            not np.isfinite(masks).all() or masks.min() < 0 or masks.max() > 1.001):
        raise ValueError("Invalid annotation grid")
    np.testing.assert_allclose(masks.mean((1, 2)), old.mean((1, 2)), atol=1e-5)
    return meta, masks, centers


if __name__ == "__main__":
    info, y, *_ = dataset()
    images(info, len(y))
    if not (OUT / "masks.json").exists():
        prepare(GRID, ROOT, OUT)
    load_targets(info, len(y))
