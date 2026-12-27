"""Screen candidate MRI collections for overlap. No image data is exported to results."""
import argparse
import csv
import io
import json
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from backend.config import CLASS_NAMES
from training.dedupe import groups_for
from training.kaggle_v2 import ARCHIVE, ARCHIVE_SHA256
from training.prepare import CUTOFF, digest, file_digest

ROOT = Path("prepared/sources")
REPORT = Path("results/source-audit.json")
# Mendeley Data releases and SHA-256 of the inner publisher archives.
SOURCES = {
    "br": ("8kdbnj3gjb", 1, "0d4f815683003eef49f19e2c1326630d930d7178f55a84e4a365ed0f7b8ec2ce"),
    "bd": ("zwr4ntf94j", 9, "0d8fdb6a88b2c65019c11abfd20e0693ffb7b2296955598202303840b9be0c24"),
    "multi": ("82mtzd8x72", 3, "3179d61169ed3e23717bfe78838a7feaeb6fb8e259546fbb45cf297feee98106"),
    "pm": ("m7w55sw88b", 2, "3ccb020bb1f79052c261950d3628b6d3228bf76df2f394038c2d8753ef4583c9"),
}
STUDY_HASH = "992329c55f33858d397e26d85bfcc0488e5246745c65c4e5b4e4fc1ee1bf3b7b"


def fetch(url, path):
    if not path.exists():
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=180) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out)
        tmp.replace(path)


def download():
    ROOT.mkdir(exist_ok=True, parents=True)
    for key, (slug, version, sha) in SOURCES.items():
        path = ROOT / f"{key}.zip"
        if not path.exists():
            package = ROOT / f"{key}-package.zip"
            fetch(f"https://data.mendeley.com/public-api/zip/{slug}/download/{version}", package)
            with zipfile.ZipFile(package) as z:
                matches = [p for p in z.infolist() if p.filename.endswith(
                    "Raw Data.zip" if key == "pm" else ".zip") and p.file_size < 250_000_000]
                if len(matches) != 1:
                    raise ValueError(f"Unexpected archive for {key}")
                content = z.read(matches[0])
                if digest(content) != sha:
                    raise ValueError(f"Archive mismatch for {key}")
                path.write_bytes(content)
    fetch("https://zenodo.org/api/records/25648842/files/adcaf_final_results%20(1).zip/content",
          ROOT / "study.zip")


def inventory(source):
    if source == "kaggle":
        archive, expected = ARCHIVE, ARCHIVE_SHA256
    else:
        archive, expected = ROOT / f"{source}.zip", SOURCES[source][2]
    if file_digest(archive) != expected:
        raise ValueError(f"Unrecognized release for {source}")
    with zipfile.ZipFile(archive) as z:
        if source == "br":
            meta = next(p for p in z.namelist() if p.endswith("/metadata.csv"))
            data = csv.DictReader(io.StringIO(z.read(meta).decode("utf-8-sig")))
            checks = {r["Relative_Path"]: r["SHA256"].lower() for r in data}
        for p in sorted(z.namelist()):
            parts = p.split("/")
            if len(parts) < 3 or not p.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            label = parts[-2].lower().replace("_", "").replace(" ", "")
            if source == "pm":
                label = label.removeprefix("512").replace("normal", "notumor")
            label = {"healthy": "notumor", "pituitarymacroadenoma": "pituitary"}.get(label, label)
            if label not in CLASS_NAMES:
                raise ValueError(p)
            split = "unsplit" if source in ("multi", "pm") else parts[-3].lower()
            split = {"training": "train", "testing": "test", "val": "validation"}.get(split, split)
            raw = z.read(p)
            sha = digest(raw)
            if source == "br" and checks.pop("/".join(parts[-3:])) != sha:
                raise ValueError("BrTCMI metadata mismatch")
            with Image.open(io.BytesIO(raw)) as im:
                gray = ImageOps.exif_transpose(im).convert("L")
                thumb = np.asarray(gray.resize((48, 48)))
                row = dict(source=source, path=p, split=split, label=label, sha=sha,
                           size=f"{gray.width}x{gray.height}", pixels=digest(gray.tobytes()))
            yield row, thumb
        if source == "br" and checks:
            raise ValueError("Missing BrTCMI records")


def summarize(rows, groups):
    buckets = defaultdict(list)
    for r, g in zip(rows, groups, strict=True):
        r["group"] = int(g)
        buckets[int(g)].append(r)
    kaggle = [r for r in rows if r["source"] == "kaggle"]
    raw = {r["sha"] for r in kaggle}
    pixels = {(r["size"], r["pixels"]) for r in kaggle}
    ref = {r["group"] for r in kaggle}
    result = {}
    for source, (slug, version, sha) in SOURCES.items():
        part = [r for r in rows if r["source"] == source]
        other = {g for g, bucket in buckets.items()
                 if any(r["source"] not in ("kaggle", source) for r in bucket)}
        stats = Counter()
        seen = set()
        for r in part:
            g = r["group"]
            local = [p for p in buckets[g] if p["source"] == source]
            stats["exact_file_match"] += int(r["sha"] in raw)
            stats["exact_gray_match"] += int((r["size"], r["pixels"]) in pixels)
            stats["kaggle_group_match"] += int(g in ref)
            stats["matches_other_candidate"] += int(g in other)
            stats["within_source_split_overlap"] += int(len({p["split"] for p in local}) > 1)
            if g in ref:
                reason = "kaggle_overlap"
            elif len({p["label"] for p in buckets[g]}) > 1:
                reason = "conflicting_labels"
            elif len({p["split"] for p in local}) > 1:
                reason = "split_overlap"
            elif g in seen:
                reason = "duplicate"
            else:
                reason = "candidate"
            seen.add(g)
            r["status"] = reason
        result[source] = dict(doi=f"10.17632/{slug}.{version}", sha256=sha, images=len(part),
                              counts=dict(Counter(r["label"] for r in part)), checks=dict(stats),
                              status=dict(Counter(r["status"] for r in part)),
                              potential_by_split={s: dict(Counter(r["label"] for r in part
                                  if r["status"] == "candidate" and r["split"] == s))
                                  for s in sorted({r["split"] for r in part})})
    return result


def group_inventory(rows, thumbs):
    print("Grouping", len(rows), flush=True)
    array = np.stack(thumbs)
    np.save(ROOT / "thumbnails.npy", array)
    (ROOT / "inventory.json").write_text(json.dumps(rows))
    groups = groups_for(array, CUTOFF)
    results = summarize(rows, groups)
    (ROOT / "audit.json").write_text(json.dumps(rows))
    report = dict(reference_sha256=ARCHIVE_SHA256, cutoff=CUTOFF, patient_ids_verified=False,
                  sources=results)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(results))


def audit():
    rows, thumbs = [], []
    for source in ["kaggle", *SOURCES]:
        print("Scanning", source, flush=True)
        for row, thumb in inventory(source):
            rows.append(row)
            thumbs.append(thumb)
    group_inventory(rows, thumbs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    if parser.parse_args().download:
        download()
    audit()
