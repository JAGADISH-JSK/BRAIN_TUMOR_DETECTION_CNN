"""Four paired preprocessing conditions, rebuilt from the same original scans."""
import json
import zipfile
from contextlib import ExitStack
from pathlib import Path

from training.grouped_pilot import PILOT
from training.kaggle_v2 import ARCHIVE, ARCHIVE_SHA256
from training.phase5_data import dataset
from training.phase6_data import enhance
from training.prepare import digest, file_digest

ROOT = Path("prepared/phase7")
OUT = Path("results/phase7")
WEIGHTS = Path("weights/phase7")
SIZES = dict(control=224, crop=224, clahe=224, resolution=320)


def prepare():
    import cv2
    cv2.setNumThreads(1)
    info, y, *_ = dataset()
    ROOT.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    meta = ROOT / "inputs.json"
    if meta.exists():
        raise FileExistsError("Inputs already generated")
    if file_digest(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("Unexpected Kaggle archive")
    rows = json.loads((PILOT / "development.json").read_text())[:len(y)]
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    trimmed = 0
    with zipfile.ZipFile(ARCHIVE) as archive, ExitStack() as stack:
        files = {k: stack.enter_context((ROOT / f"{k}.bin").open("wb")) for k in SIZES}
        for i, row in enumerate(rows):
            raw = archive.read(row["path"])
            if digest(raw) != row["sha"]:
                raise ValueError("Image changed")
            for k, size in SIZES.items():
                image, fraction = enhance(raw, clahe if k == "clahe" else None,
                                          size=size, trim=k == "crop")
                trimmed += int(fraction > 0)
                files[k].write(image.tobytes())
            if i % 500 == 0:
                print(i, flush=True)
    manifest = dict(manifest=info["manifest"], count=len(y), trimmed=trimmed, sizes=SIZES,
                    opencv=cv2.__version__,
                    hashes={k: file_digest(ROOT / f"{k}.bin") for k in SIZES})
    meta.write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


if __name__ == "__main__":
    prepare()
