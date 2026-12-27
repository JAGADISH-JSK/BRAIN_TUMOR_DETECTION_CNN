"""Trace the shared, opposite-subtype errors without changing any labels."""
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from backend.config import CLASS_NAMES
from training.audit_sources import ROOT as SOURCES
from training.grouped_pilot import PILOT
from training.phase5_data import dataset
from training.phase6_report import previous
from training.phase7_data import OUT, ROOT


def target_mask(y, old):
    pred = old.mean(0).argmax(1)
    return (old.argmax(2) != y).all(0) & (y < 2) & (pred == 1-y)


def records():
    with zipfile.ZipFile(SOURCES / "study.zip") as z:
        def table(name):
            return csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig")))
        study = {r["path"]: r for r in table("split_manifest.csv")}
        fig = {Path(r["file"]).stem: r for r in table("figshare_index.csv")}
        crops = {r["path"]: r for r in table("crop_audit.csv")}
    return study, fig, crops


def audit():
    info, y, fold, groups, _ = dataset()
    rows = json.loads((PILOT / "development.json").read_text())[:len(y)]
    old = previous(info, fold, y)
    selected = target_mask(y, old)
    scores = old.mean(0)
    pred = scores.argmax(1)
    study, fig, crops = records()
    with (ROOT.parent / "phase6" / "review_after.csv").open(encoding="utf-8") as f:
        before = {int(r["index"]): r for r in csv.DictReader(f)
                  if {r["label"], r["ensemble"]} == set(CLASS_NAMES[:2])}
    np.testing.assert_array_equal(sorted(before), np.flatnonzero(selected))
    if len(before) != 82:
        raise ValueError("Unexpected historical cohort")
    cases = []
    for i in np.flatnonzero(selected):
        row = rows[i]
        path = row["path"]
        meta = study[path]
        if (before[i]["path"] != path or meta["sha256"] != row["sha"]
                or meta["cls"] != CLASS_NAMES[y[i]] or meta["grouped"] not in ("train", "val")):
            raise ValueError("Inconsistent metadata")
        source = fig.get(meta["figshare_id"])
        match = "unlinked"
        if source:
            match = "consistent" if (source["cls"] == meta["cls"] and
                                     source["patient"] == meta["patient"]) else "conflict"
        peers = (groups == groups[i]) & (y == y[i])
        peers[i] = False
        cases.append(dict(index=int(i), path=path, label=row["label"], origin=row["origin"],
                          fold=int(fold[i]), group=int(groups[i]), figshare_check=match,
                          width=int(meta["w"]), height=int(meta["h"]),
                          crop_flag=int(crops[path]["crop_suspect"]),
                          same_label_peers=int(peers.sum()), correct_peers=int(sum(peers & (pred == y))),
                          mixed_labels=int(len(set(y[groups == groups[i]])) > 1),
                          phase5=CLASS_NAMES[pred[i]], score=float(scores[i, pred[i]]),
                          unanimous=int((old[:, i].argmax(1) == pred[i]).all()),
                          phase6_eff320=before[i]["eff320"]))
    origins = np.array([r["origin"] for r in rows])
    strata = {}
    for origin in np.unique(origins[y < 2]):
        strata[str(origin)] = {}
        for c in range(2):
            mask = (origins == origin) & (y == c)
            strata[str(origin)][CLASS_NAMES[c]] = dict(total=int(mask.sum()),
                shared_swaps=int(sum(selected & mask)), all_swaps=int(sum(mask & (pred == 1-c))))
    counts = Counter(groups[selected])
    out = dict(manifest=info["manifest"], count=len(cases), groups=len(counts),
               by_label=Counter(r["label"] for r in cases), by_source=strata,
               figshare_check=Counter(r["figshare_check"] for r in cases),
               group_size_histogram=Counter(counts.values()),
               group_count_with_multiple_errors=sum(v > 1 for v in counts.values()),
               with_peers=sum(r["same_label_peers"] > 0 for r in cases),
               with_correct_peer=sum(r["correct_peers"] > 0 for r in cases),
               mixed_label_rows=sum(r["mixed_labels"] for r in cases),
               flagged_by_crop_audit=sum(r["crop_flag"] for r in cases),
               unanimous=sum(r["unanimous"] for r in cases),
               score_at_least_90=sum(r["score"] >= .9 for r in cases),
               recovered_by_eff320=sum(r["phase6_eff320"] == r["label"] for r in cases),
               labels_changed=0)
    ROOT.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "audit.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    (OUT / "audit.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(out))


if __name__ == "__main__":
    audit()
