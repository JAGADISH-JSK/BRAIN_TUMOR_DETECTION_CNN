"""Generate local, label-independent high-resolution inputs for the same development rows."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from training.grouped_pilot import PILOT
from training.kaggle_v2 import ARCHIVE, ARCHIVE_SHA256
from training.phase5_data import dataset
from training.prepare import digest, file_digest

ROOT = Path("prepared/phase6")
OUT = Path("results/phase6")
WEIGHTS = Path("weights/phase6")
SIZE = 320


def enhance(raw, clahe, *, size=SIZE, trim=True):
    import cv2
    with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as src:
        if min(src.size) < 32 or src.width * src.height > 16_000_000:
            raise ValueError("Invalid size")
        x = np.asarray(ImageOps.exif_transpose(src).convert("L"))
    high = float(np.percentile(x, 99.5))
    if not high or x.min() == x.max():
        raise ValueError("Unusable image")
    # Only trim dark margins. Keep a safety margin and cap trimming on every side.
    mask = x > high * .065
    def bounds(lines):
        positions = np.flatnonzero(lines)
        n = len(lines)
        pad = max(1, round(.035*n))
        cap = int(.12*n)
        return max(0, min(cap, positions[0]-pad)), min(n, max(n-cap, positions[-1]+1+pad))

    top, bottom = bounds(mask.any(axis=1))
    left, right = bounds(mask.any(axis=0))
    crop = x[top:bottom, left:right] if trim else x
    scaled = np.clip(crop.astype("float32") * (255./high), 0, 255).astype("uint8")
    fitted = np.asarray(ImageOps.pad(Image.fromarray(scaled), (size, size),
                                    method=Image.Resampling.BICUBIC, color=0))
    if clahe is None:
        return fitted, 1 - crop.size/x.size
    enhanced = cv2.addWeighted(fitted, .65, clahe.apply(fitted), .35, 0.)
    enhanced[fitted == 0] = 0
    return enhanced, 1 - crop.size/x.size


def prepare():
    import cv2
    info, y, _, _, _ = dataset()
    ROOT.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    if (ROOT / "inputs.json").exists():
        raise FileExistsError("Phase 6 inputs already prepared")
    if file_digest(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("Incorrect source archive")
    cv2.setNumThreads(1)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    rows = json.loads((PILOT / "development.json").read_text())[:len(y)]
    trim = []
    path = ROOT / "images.bin"
    with zipfile.ZipFile(ARCHIVE) as z, path.open("wb") as out:
        for i, row in enumerate(rows):
            raw = z.read(row["path"])
            if digest(raw) != row["sha"]:
                raise ValueError("Image hash mismatch")
            x, fraction = enhance(raw, clahe)
            out.write(x.tobytes())
            trim.append(fraction)
            if i % 500 == 0:
                print("Processed", i, flush=True)
    meta = dict(manifest=info["manifest"], sha256=file_digest(path), count=len(y),
                size=SIZE, trimmed=int(np.count_nonzero(trim)), median_trim=float(np.median(trim)),
                opencv=cv2.__version__)
    print(meta)
    (ROOT / "inputs.json").write_text(json.dumps(meta, indent=2) + "\n")


def images(info, n):
    meta = json.loads((ROOT / "inputs.json").read_text())
    path = ROOT / "images.bin"
    if (meta["manifest"] != info["manifest"] or meta["count"] != n or meta["size"] != SIZE
            or file_digest(path) != meta["sha256"] or path.stat().st_size != n*SIZE*SIZE):
        raise ValueError("Phase 6 input mismatch")
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(n, SIZE, SIZE, 1))


if __name__ == "__main__":
    prepare()
