"""Prepare auditable, disjoint MRI inputs without editing the source tree."""
import argparse
import csv
import hashlib
import io
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from backend.config import CLASS_NAMES, IMG_SIZE

SPLITS = ("train", "validation", "calibration", "test")
CUTOFF = 0.995
DEFAULT_OUTPUT = Path("prepared/mri-v1")
RECORD_BYTES = IMG_SIZE * IMG_SIZE * 3 + 1
FIELDS = ("path", "label", "width", "height", "sha256", "pixels_sha256",
          "group", "pre_augmented", "split", "reason")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(root):
    for source in ("Training", "Testing"):
        folder = root / source
        classes = {d.name for d in folder.iterdir() if d.is_dir()}
        if classes != set(CLASS_NAMES):
            raise ValueError(f"Unexpected class folders in {folder}: {classes}")
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                if path.parent.parent != folder:
                    raise ValueError(f"Unexpected file layout: {path}")
                yield path


def decode(raw):
    """Phase 3 input contract. Pad instead of stretching, no intensity normalization here."""
    with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as src:
        if min(src.size) < 32 or src.width * src.height > 16_000_000:
            raise ValueError("unsupported_size")
        if getattr(src, "is_animated", False):
            raise ValueError("multiple_frames")
        src = ImageOps.exif_transpose(src)
        gray = src.convert("L")
        thumb = np.asarray(gray.resize((48, 48)))
        if thumb.max() == thumb.min():
            raise ValueError("blank")
        rgb = ImageOps.pad(src.convert("RGB"), (IMG_SIZE, IMG_SIZE),
                           method=Image.Resampling.BICUBIC, color="black")
        return src.size, thumb, np.asarray(rgb)


def scan(root):
    good, rejected, thumbnails = [], [], []
    for i, path in enumerate(inventory(root), 1):
        raw = path.read_bytes()
        row = dict(path=path.relative_to(root).as_posix(), label=path.parent.name,
                   sha256=digest(raw), split="excluded", reason="",
                   pre_augmented=int(bool(re.search(r"(^|[-_])aug([-_]|$)", path.stem, re.I))))
        try:
            (w, h), thumb, rgb = decode(raw)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            row["reason"] = "invalid_image"
            rejected.append(row)
            print("Excluded", row["path"], error)
            continue
        if row["label"] not in CLASS_NAMES:
            raise ValueError(f"Unexpected label at {path}")
        row.update(width=w, height=h, pixels_sha256=digest(rgb.tobytes()))
        good.append(row)
        thumbnails.append(thumb)
        if i % 1000 == 0:
            print("Decoded", i, flush=True)
    if not good:
        raise ValueError("No readable MRI images")
    return good, rejected, np.stack(thumbnails)


def assign(rows, groups, seed):
    """Reserve all test groups first, then stratify one eligible image per group."""
    buckets = defaultdict(list)
    # Some Kaggle files have byte-identical copies without the original aug token.
    # Keep every alias of a known augmentation out of all four partitions.
    augmented = {r["sha256"] for r in rows if r["pre_augmented"]}
    for row, group in zip(rows, groups, strict=True):
        row["pre_augmented"] = int(row["sha256"] in augmented)
        row["group"] = int(group)
        row["split"] = "excluded"
        row["reason"] = ""
        buckets[int(group)].append(row)
    eligible = defaultdict(list)
    for members in buckets.values():
        if len({r["label"] for r in members}) > 1:
            for r in members:
                r["reason"] = "conflicting_labels"
            continue
        reserved = any(r["path"].startswith("Testing/") for r in members)
        candidates = []
        for r in members:
            if reserved and r["path"].startswith("Training/"):
                r["reason"] = "matches_test"
            elif r["pre_augmented"]:
                r["reason"] = "pre_augmented"
            else:
                candidates.append(r)
        if not candidates:
            continue
        # Deterministic representative, independent of a model or prediction.
        candidates.sort(key=lambda r: (r["sha256"], r["path"]))
        representative = candidates[0]
        for r in candidates[1:]:
            r["reason"] = "duplicate_or_similar"
        if reserved:
            representative["split"] = "test"
        else:
            eligible[representative["label"]].append(representative)

    for label in CLASS_NAMES:
        members = sorted(eligible[label], key=lambda r: digest(f"{seed}:{r['sha256']}".encode()))
        n = len(members)
        val, cal = max(1, round(.15 * n)), max(1, round(.10 * n))
        if n <= val + cal:
            raise ValueError(f"Too few groups for {label}")
        for i, r in enumerate(members):
            r["split"] = "calibration" if i < cal else "validation" if i < cal + val else "train"


def validate(rows):
    sources = set()
    assigned = [r for r in rows if r["split"] in SPLITS]
    for r in rows:
        if r["path"] in sources:
            raise ValueError("Duplicate inventory entry")
        sources.add(r["path"])
        if r["split"] not in (*SPLITS, "excluded"):
            raise ValueError("Unknown partition")
        if (r["split"] == "excluded") != bool(r["reason"]):
            raise ValueError("Missing or inconsistent exclusion reason")
    test_groups = {str(r["group"]) for r in rows
                   if r["path"].startswith("Testing/") and r.get("group", "") != ""}
    flagged = {r["sha256"] for r in rows if int(r["pre_augmented"])}
    for r in assigned:
        if (r["split"] == "test") != r["path"].startswith("Testing/"):
            raise ValueError("Source split changed")
        if r["split"] != "test" and str(r["group"]) in test_groups:
            raise ValueError("Group shared with original test set")
        if r["sha256"] in flagged:
            raise ValueError("Pre-augmented input found")
    for key in ("group", "sha256", "pixels_sha256"):
        if len(set(str(r[key]) for r in assigned)) != len(assigned):
            raise ValueError(f"Repeated {key} in prepared data")
    counts = {s: dict(Counter(r["label"] for r in assigned if r["split"] == s)) for s in SPLITS}
    for split, values in counts.items():
        if set(values) != set(CLASS_NAMES):
            raise ValueError(f"Missing classes in {split}")
    return counts


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare(root, output, seed):
    from training.dedupe import groups_for

    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new --output for a new version.")
    rows, invalid, thumbnails = scan(root)
    groups = groups_for(thumbnails, CUTOFF)
    assign(rows, groups, seed)
    test_groups = {r["group"] for r in rows if r["path"].startswith("Testing/")}
    matches = sum(r["group"] in test_groups and r["path"].startswith("Training/") for r in rows)
    rows += invalid
    counts = validate(rows)
    totals = {s: sum(counts[s].values()) for s in SPLITS}
    summary = dict(seed=seed, classes=CLASS_NAMES, size=IMG_SIZE, cutoff=CUTOFF,
                   images=len(rows), groups=len(set(groups)), invalid=len(invalid),
                   train_images_matching_test=matches, counts=counts, totals=totals,
                   pre_augmented=sum(r["pre_augmented"] for r in rows),
                   conflicts=len({r["group"] for r in rows if r["reason"] == "conflicting_labels"}),
                   excluded=dict(Counter(r["reason"] for r in rows if r["reason"])),
                   patient_ids_available=False, record_bytes=RECORD_BYTES)
    print(json.dumps(summary, indent=2), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        write_csv(stage / "manifest.csv", rows)
        write_csv(stage / "excluded.csv", [r for r in rows if r["reason"]])
        for split in SPLITS:
            chosen = [r for r in rows if r["split"] == split]
            # Interleave classes before the bounded runtime shuffle.
            chosen.sort(key=lambda r: digest(f"{seed}:order:{r['sha256']}".encode()))
            write_csv(stage / f"{split}.csv", chosen)
            with (stage / f"{split}.bin").open("wb") as f:
                for r in chosen:
                    raw = (root / r["path"]).read_bytes()
                    rgb = decode(raw)[2].tobytes()
                    if digest(raw) != r["sha256"] or digest(rgb) != r["pixels_sha256"]:
                        raise ValueError(f"Source changed during packing: {r['path']}")
                    f.write(bytes([CLASS_NAMES.index(r["label"])]))
                    f.write(rgb)
            print("Packed", split, len(chosen), flush=True)
        summary["checksums"] = {p.name: file_digest(p) for p in sorted(stage.iterdir())}
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        verify(stage)
        stage.rename(output)
    print("Ready:", output)


def verify(folder):
    summary = json.loads((folder / "summary.json").read_text())
    if summary["classes"] != CLASS_NAMES or summary["size"] != IMG_SIZE:
        raise ValueError("Unexpected class order or image resolution")
    for name, expected in summary["checksums"].items():
        if file_digest(folder / name) != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    with (folder / "manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if validate(rows) != summary["counts"] or len(rows) != summary["images"]:
        raise ValueError("Manifest counts are inconsistent")
    for split in SPLITS:
        expected = {r["path"]: r for r in rows if r["split"] == split}
        with (folder / f"{split}.csv").open(encoding="utf-8") as f, (folder / f"{split}.bin").open("rb") as stream:
            for r in csv.DictReader(f):
                record = stream.read(RECORD_BYTES)
                if (r != expected.pop(r["path"]) or len(record) != RECORD_BYTES or
                        record[0] != CLASS_NAMES.index(r["label"]) or digest(record[1:]) != r["pixels_sha256"]):
                    raise ValueError(f"Record mismatch: {r['path']}")
            if expected or stream.read(1):
                raise ValueError(f"Inconsistent length for {split}")
    print("Verified checksums, split isolation, labels and every packed image.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.output)
    else:
        prepare(args.data_dir, args.output, args.seed)
