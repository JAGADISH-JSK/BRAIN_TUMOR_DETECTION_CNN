"""Prepare a development-only pilot. Keep both external and published test rows reserved."""
import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from backend.config import CLASS_NAMES
from training.audit_sources import ROOT, STUDY_HASH, SOURCES
from training.kaggle_v2 import ARCHIVE, ARCHIVE_SHA256, PREPARED
from training.prepare import decode, digest, file_digest

PILOT = ROOT / "pilot"
RESULTS = Path("results/grouped-pilot")
FOLDS = 5


def study_rows():
    path = ROOT / "study.zip"
    if file_digest(path) != STUDY_HASH:
        raise ValueError("Unexpected grouping release")
    with zipfile.ZipFile(path) as z:
        reader = csv.DictReader(io.StringIO(z.read("split_manifest.csv").decode("utf-8-sig")))
        study = {r["path"]: r for r in reader}
    with (PREPARED / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(study) != len(rows) or len(rows) != 7200:
        raise ValueError("Different image inventory")
    for r in rows:
        meta = study[r["path"]]
        if (r["sha256"] != meta["sha256"] or r["label"] != meta["cls"]
                or CLASS_NAMES[int(meta["y"])] != r["label"]):
            raise ValueError("Image/label mismatch")
        r.update({k: meta[k] for k in ("patient", "dup_group", "grouped", "source")})
        r["study_group"] = meta["group"]
    return rows


def prior_overlap(rows):
    report = {}
    for key in ("patient", "dup_group", "study_group"):
        train = {r[key] for r in rows if r["split"] == "train" and r[key]}
        report[key] = {}
        for s in ("validation", "calibration", "test"):
            group = [r[key] for r in rows if r["split"] == s]
            report[key][s] = dict(total=len(group), unknown=group.count(""),
                                  shared_ids=len(set(group) & train),
                                  slices_matching_training=sum(k in train for k in group))
    return report


def components(rows):
    # Join all edges before exclusions so that even an omitted alias links its copies.
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first = {}
    for i, r in enumerate(rows):
        for key in ("patient", "dup_group", "study_group", "group", "sha256", "pixels_sha256"):
            if r[key]:
                j = first.setdefault((key, r[key]), i)
                parents[find(i)] = find(j)
    return [find(i) for i in range(len(rows))]


def development(rows):
    ids = components(rows)
    reserved = {g for g, r in zip(ids, rows) if r["grouped"] == "test"}
    conflicting = set()
    labels = defaultdict(set)
    for r in rows:
        labels[r["dup_group"]].add(r["label"])
    conflicting.update(k for k, v in labels.items() if len(v) > 1)
    pool = {}
    for r, g in sorted(zip(rows, ids), key=lambda pair: pair[0]["sha256"]):
        if (g in reserved or r["grouped"] not in ("train", "val")
                or r["reason"] == "conflicting_labels" or int(r["pre_augmented"])
                or r["dup_group"] in conflicting):
            continue
        pool.setdefault(r["group"], dict(path=r["path"], sha=r["sha256"], label=r["label"],
                                        source="kaggle", component=g, origin=r["source"]))
    selected = list(pool.values())
    groups = np.array([r["component"] for r in selected])
    y = np.array([r["label"] for r in selected])
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=42)
    for fold, (fit, valid) in enumerate(splitter.split(y, y, groups)):
        if set(groups[fit]) & set(groups[valid]) or set(y[valid]) != set(CLASS_NAMES):
            raise ValueError("Overlapping or incomplete fold")
        for i in valid:
            selected[i]["fold"] = fold
    return selected


def pack(selected):
    with (PILOT / "development.bin").open("wb") as out:
        for key, archive, sha in [("kaggle", ARCHIVE, ARCHIVE_SHA256),
                                  ("br", ROOT / "br.zip", SOURCES["br"][2])]:
            if file_digest(archive) != sha:
                raise ValueError("Archive mismatch")
            print("Packing", key, flush=True)
            with zipfile.ZipFile(archive) as z:
                for r in selected:
                    if r["source"] != key:
                        continue
                    raw = z.read(r["path"])
                    if digest(raw) != r["sha"]:
                        raise ValueError("Record mismatch")
                    out.write(decode(raw)[2].tobytes())


def prepare():
    PILOT.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True, parents=True)
    rows = study_rows()
    selected = development(rows)
    audited = json.loads((ROOT / "audit.json").read_text())
    br = [r for r in audited if r["source"] == "br" and r["status"] == "candidate"]
    extra = [dict(path=r["path"], sha=r["sha"], source="br", label=r["label"],
                  component=-1, fold=-1) for r in br if r["split"] == "train"]
    info = dict(study="10.5281/zenodo.25648842", matched_files=len(rows),
                prior_overlap=prior_overlap(rows), patient_coverage=sum(bool(r["patient"]) for r in rows),
                kaggle_development=len(selected), components=len(set(r["component"] for r in selected)),
                folds=[dict(Counter(r["label"] for r in selected if r["fold"] == f)) for f in range(FOLDS)],
                external_train=dict(Counter(r["label"] for r in extra)),
                external_test_reserved=sum(r["split"] == "test" for r in br))
    print(json.dumps(info), flush=True)
    selected.extend(extra)
    manifest = PILOT / "development.json"
    manifest.write_text(json.dumps(selected))
    pack(selected)
    info["manifest"] = file_digest(manifest)
    info["data"] = file_digest(PILOT / "development.bin")
    (RESULTS / "groups.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
