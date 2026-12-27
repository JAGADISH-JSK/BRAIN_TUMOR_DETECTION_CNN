"""Compare the pinned Kaggle release with local MRI files, then prepare it independently."""
import argparse
import csv
import json
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from backend.config import CLASS_NAMES
from training.prepare import SPLITS, digest, file_digest, inventory, prepare, verify

SLUG = "masoudnickparvar/brain-tumor-mri-dataset"
ARCHIVE_SHA256 = "882817250048c78ef7a759cf23e540d7b581f2327b16663c9d3db12f5d2ffdb4"
DOWNLOADS = Path("prepared/kaggle")
ARCHIVE = DOWNLOADS / "brain-tumor-mri-v2.zip"
RAW = DOWNLOADS / "v2"
PREPARED = Path("prepared/kaggle-v2")
REFERENCE = Path("prepared/mri-v1")
REPORT = Path("results/kaggle-v2-comparison.json")


def unpack(archive, destination):
    # Restrict extraction to this verified archive and its expected class directories.
    if file_digest(archive) != ARCHIVE_SHA256:
        raise ValueError("Archive differs from the pinned Kaggle version 2 ZIP")
    with zipfile.ZipFile(archive) as z:
        info = z.infolist()
        if len(info) != 7200 or sum(i.file_size for i in info) != 167848957:
            raise ValueError("Unexpected release inventory")
        expected = {}
        for i in info:
            parts = i.filename.split("/")
            if (len(parts) != 3 or parts[0] not in ("Training", "Testing") or
                    parts[1] not in CLASS_NAMES or not parts[2].endswith(".jpg") or
                    "\\" in i.filename or ":" in i.filename or i.filename in expected):
                raise ValueError(f"Unexpected ZIP entry: {i.filename}")
            expected[i.filename] = digest(z.read(i))
        if not destination.exists():
            with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
                root = Path(tmp) / "images"
                for i in info:
                    target = root / i.filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as f:
                        f.write(z.read(i))
                root.rename(destination)
    if hashes(destination) != expected:
        raise ValueError("Extracted files differ from archive")
    return expected


def hashes(folder):
    return {p.relative_to(folder).as_posix(): file_digest(p) for p in inventory(folder)}


def compare(local, kaggle):
    def index(paths):
        by_hash = defaultdict(list)
        for path, sha in paths.items():
            by_hash[sha].append(path)
        return by_hash

    left, right = index(local), index(kaggle)
    differences = []
    for path, sha in sorted(kaggle.items()):
        if local.get(path) == sha:
            continue
        matches = left.get(sha, [])
        differences.append(dict(kaggle_path=path, sha256=sha, local_match="|".join(sorted(matches)),
                                same_split=any(m.split("/")[0] == path.split("/")[0] for m in matches),
                                same_class=any(m.split("/")[1] == path.split("/")[1] for m in matches)))
    counts = {}
    for group in sorted({p.rsplit("/", 1)[0] for p in local.keys() | kaggle.keys()}):
        counts[group] = {name: sum(p.startswith(group + "/") for p in paths)
                         for name, paths in [("local", local), ("kaggle", kaggle)]}
    return dict(local_files=len(local), kaggle_files=len(kaggle), by_folder=counts,
                local_unique_bytes=len(left), kaggle_unique_bytes=len(right),
                same_path_and_bytes=len(kaggle) - len(differences),
                shared_unique_hashes=len(left.keys() & right.keys()),
                local_only_hashes=len(left.keys() - right.keys()),
                kaggle_only_hashes=len(right.keys() - left.keys()),
                extra_exact_copies=len(kaggle) - len(right),
                repeated_hashes=sum(len(v) > 1 for v in right.values()),
                cross_folder_hashes=sum(len({p.split("/")[0] for p in v}) > 1 for v in right.values()),
                cross_label_hashes=sum(len({p.split("/")[1] for p in v}) > 1 for v in right.values()),
                extras_matching_local_class_and_split=sum(
                    any(m.rsplit("/", 1)[0] == d["kaggle_path"].rsplit("/", 1)[0]
                        for m in left.get(d["sha256"], [])) for d in differences)), differences


def check_source(folder, source):
    verify(folder)
    with (folder / "manifest.csv").open(encoding="utf-8") as f:
        observed = {row["path"]: row["sha256"] for row in csv.DictReader(f)}
    if observed != source:
        raise ValueError(f"Source changed relative to {folder}/manifest.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=Path("data"))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    meta = json.loads((DOWNLOADS / "metadata.json").read_text(encoding="utf-8"))
    if meta["ref"] != SLUG or meta["currentVersionNumber"] != 2:
        raise ValueError("Expected Kaggle metadata for version 2")
    print("Checking ZIP and original images...", flush=True)
    kaggle = unpack(ARCHIVE, RAW)
    if not (args.local / "Training").exists() and not (args.local / "Testing").exists():
        if not PREPARED.exists():
            prepare(RAW, PREPARED, seed=42)
        check_source(PREPARED, kaggle)
        print("Kaggle verified. No local reference. Existing comparison report preserved.")
        return
    local = hashes(args.local)
    report, differences = compare(local, kaggle)
    print(json.dumps(report, indent=2), flush=True)
    with (DOWNLOADS / "differences.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=["kaggle_path", "sha256", "local_match", "same_split", "same_class"])
        out.writeheader()
        out.writerows(differences)
    report.update(source=f"https://www.kaggle.com/datasets/{SLUG}/versions/2",
                  author="Masoud Nickparvar", license=meta["licenseName"], version=2,
                  published=meta["lastUpdated"], archive_sha256=ARCHIVE_SHA256)
    if not PREPARED.exists():
        prepare(RAW, PREPARED, seed=42)
    check_source(PREPARED, kaggle)
    summary = json.loads((PREPARED / "summary.json").read_text())
    report["prepared"] = summary
    if args.reference.exists():
        check_source(args.reference, local)
        report["identical_packed_splits"] = {
            s: file_digest(args.reference / f"{s}.bin") == summary["checksums"][f"{s}.bin"]
            for s in SPLITS}
        print("Identical packed splits:", report["identical_packed_splits"])
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", REPORT)


if __name__ == "__main__":
    main()
