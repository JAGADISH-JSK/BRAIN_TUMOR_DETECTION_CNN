"""Align source masks with development scans. Rejected matches retain classification labels."""
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from training.grouped_pilot import PILOT
from training.phase5_data import dataset
from training.phase7_audit import records
from training.prepare import file_digest
from training.region_sources import ARCHIVES, OUT, ROOT, verify

MIN_CORR = .98
MIN_GAP = .01
GRID = 7


def orient(x, code):
    return np.rot90(x[:, ::-1] if code >= 4 else x, code % 4)


def align(source, target):
    import cv2

    def normalized(x):
        a = cv2.resize(x.astype("float32"), (96, 96), interpolation=cv2.INTER_AREA)
        a -= a.mean()
        return a / max(float(np.sqrt((a*a).sum())), 1e-8)

    a, b = normalized(source), normalized(target)
    scores = np.array([(orient(a, k) * b).sum() for k in range(8)])
    best = int(scores.argmax())
    gap = scores[best] - np.sort(scores)[-2]
    return best, float(scores[best]), float(gap)


def read_mat(raw):
    import h5py
    with h5py.File(io.BytesIO(raw), "r") as f:
        data = f["cjdata"]
        pid = "".join(chr(int(c)) for c in data["PID"][()].ravel()).strip()
        label = {1: "meningioma", 2: "glioma", 3: "pituitary"}[int(data["label"][()].item())]
        x = data["image"][()].T
        mask = data["tumorMask"][()].T > 0
    return x, mask, pid, label


def prepare(grid=GRID, root=ROOT, out=OUT):
    import cv2
    cv2.setNumThreads(1)
    info, y, folds, _, _ = dataset()
    study, _, _ = records()
    rows = json.loads((PILOT / "development.json").read_text())[:len(y)]
    if file_digest(PILOT / "development.bin") != info["data"]:
        raise ValueError("Development data changed")
    images = np.memmap(PILOT / "development.bin", mode="r", dtype=np.uint8,
                       shape=(len(y), 224, 224, 3))
    refs = {}
    for i, row in enumerate(rows):
        meta = study[row["path"]]
        if meta["sha256"] != row["sha"] or meta["grouped"] not in ("train", "val"):
            raise ValueError("Invalid training source")
        if meta["has_mask"] == "1" and meta["figshare_id"]:
            refs.setdefault(meta["figshare_id"], []).append(i)

    quality = np.zeros((len(y), 3), "float32")
    masks = np.zeros((len(y), grid, grid), "float32")
    centers = np.zeros_like(masks, dtype=bool)
    skipped, orientations = Counter(), Counter()
    for key in ARCHIVES:
        archive = ROOT / f"{key}.zip"
        verify(key, archive)
        with zipfile.ZipFile(archive) as z:
            for path in z.namelist():
                if not path.endswith(".mat"):
                    continue
                ids = refs.pop(Path(path).stem, [])
                if not ids:
                    continue
                source, mask, pid, label = read_mat(z.read(path))
                for i in ids:
                    row = rows[i]
                    if pid != study[row["path"]]["patient"] or label != row["label"]:
                        skipped["record_disagreement"] += 1
                        continue
                    if (mask.shape != source.shape or not mask.any() or
                            source.shape[0] != source.shape[1]):
                        skipped["invalid_shape_or_empty"] += 1
                        continue
                    code, corr, gap = align(source, images[i, :, :, 0])
                    quality[i] = [code, corr, gap]
                    if corr < MIN_CORR or gap < MIN_GAP:
                        skipped["weak_or_ambiguous"] += 1
                        continue
                    mk = orient(mask, code)
                    masks[i] = cv2.resize(mk.astype("float32"), (grid, grid), interpolation=cv2.INTER_AREA)
                    pos = ((np.arange(grid)+.5)*len(mk)/grid).astype(int)
                    centers[i] = mk[np.ix_(pos, pos)]
                    orientations[str(code)] += 1
        print(key, "accepted", sum(orientations.values()), flush=True)
    if refs:
        raise ValueError("Missing source files")
    valid = masks.sum(axis=(1, 2)) > 0
    if valid.sum() != sum(orientations.values()) or not valid.any() or (y[valid] == 2).any():
        raise ValueError("Unexpected mask inventory")
    root.mkdir(exist_ok=True, parents=True)
    target = root / "targets.npz"
    np.savez(target, masks=masks, centers=centers, quality=quality)
    summary = dict(manifest=info["manifest"], sha256=file_digest(target), grid=grid,
                   min_correlation=MIN_CORR, min_gap=MIN_GAP, masks=int(valid.sum()),
                   without_mask=int(sum(~valid)), rejected=skipped, orientations=orientations,
                   fold_counts=np.bincount(folds[valid]).tolist(),
                   by_label=Counter(r["label"] for i, r in enumerate(rows) if valid[i]),
                   median_correlation=float(np.median(quality[valid, 1])))
    out.mkdir(exist_ok=True, parents=True)
    (out / "masks.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary)


if __name__ == "__main__":
    prepare()
