"""Audit all Phase 5 shared mistakes and evaluate fixed Phase 6 voting rules."""
import argparse
import csv
import json

import numpy as np
from scipy.special import softmax
from sklearn.metrics import confusion_matrix

from backend.config import CLASS_NAMES, IMG_SIZE
from training.ensemble_report import CONV, DENSE, EFF, PRIMARY, REPORTS, read_fold
from training.grouped_pilot import FOLDS, PILOT
from training.phase5_data import dataset
from training.phase5_report import paired, summarize
from training.phase6_data import OUT, ROOT, WEIGHTS
from training.prepare import file_digest

MEMBERS = (DENSE, EFF, CONV)


def previous(info, fold, y):
    prior = json.loads((REPORTS / "report.json").read_text())
    if prior["manifest"] != info["manifest"] or prior["classes"] != CLASS_NAMES:
        raise ValueError("Phase 5 inventory mismatch")
    probs = np.zeros((len(MEMBERS), len(y), len(CLASS_NAMES)))
    for k in range(FOLDS):
        ids = np.flatnonzero(fold == k)
        for j, name in enumerate(MEMBERS):
            scores, _ = read_fold(name, k, ids)
            probs[j, ids] = softmax(scores.astype("float64"), axis=1)
    for name, model in zip((*MEMBERS, PRIMARY), [*probs, probs.mean(0)]):
        np.testing.assert_array_equal(confusion_matrix(y, model.argmax(1)), prior["models"][name]["matrix"])
    return probs


def describe(y, group, origins, probs):
    votes = probs.argmax(2)
    shared = (votes != y).all(0)
    pred = probs.mean(0).argmax(1)
    unanimous = (votes == votes[0]).all(0)
    counts = np.bincount(y[shared], minlength=len(CLASS_NAMES))
    details = dict(count=int(shared.sum()), groups=int(len(np.unique(group[shared]))),
                   unanimous=int(sum(shared & unanimous)), missed_by_average=int(sum(shared & (pred != y))),
                   counts=dict(zip(CLASS_NAMES, counts.tolist())),
                   matrix=confusion_matrix(y[shared], pred[shared], labels=range(len(CLASS_NAMES))).tolist(),
                   by_origin={})
    for origin in np.unique(origins):
        mask = origins == origin
        details["by_origin"][str(origin)] = dict(total=int(mask.sum()), shared=int(sum(mask & shared)))
    return shared, details


def diagnostics(info, rows, y, fold, probs, shared):
    import cv2
    path = PILOT / "development.bin"
    if file_digest(path) != info["data"]:
        raise ValueError("Changed input images")
    rgb = np.memmap(path, mode="r", dtype="uint8", shape=(len(y), IMG_SIZE, IMG_SIZE, 3))
    measures = []
    for sample in rgb:
        gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
        high = float(np.percentile(gray, 99.5))
        keep = gray > .09 * high
        measures.append([high, gray[keep].std()/(high+1), keep.mean(),
                         cv2.Laplacian(gray, cv2.CV_32F).std()/(high+1)])
    measures = np.array(measures)
    names = ["p995", "relative_contrast", "foreground_fraction", "relative_edge_strength"]
    summary = {name: dict(zip(names, np.median(measures[mask], axis=0).tolist()))
               for name, mask in [("shared", shared), ("other", ~shared)]}
    with (ROOT / "review.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "origin", "fold", "label", *MEMBERS, "ensemble", *names])
        for i in np.flatnonzero(shared):
            votes = probs[:, i].argmax(1)
            writer.writerow([i, rows[i]["path"], rows[i]["origin"], fold[i], CLASS_NAMES[y[i]],
                             *(CLASS_NAMES[j] for j in votes), CLASS_NAMES[probs[:, i].mean(0).argmax()],
                             *measures[i]])
    return summary


def scores(fold):
    probs = np.zeros((len(fold), len(CLASS_NAMES)))
    for k in range(FOLDS):
        meta = json.loads((OUT / f"fold-{k}.json").read_text())
        folder = WEIGHTS / f"fold-{k}"
        for filename, sha in meta["files"].items():
            if file_digest(folder / filename) != sha:
                raise ValueError("Phase 6 artifact mismatch")
        with np.load(folder / "scores.npz") as saved:
            ids = np.flatnonzero(fold == k)
            np.testing.assert_array_equal(ids, saved["indices"])
            probs[ids] = softmax(saved["logits"].astype("float64"), axis=1)
    np.testing.assert_allclose(probs.sum(1), 1.)
    return probs


def variants(old, new):
    return dict(phase5=old.mean(0).argmax(1), eff224=old[1].argmax(1), eff320=new.argmax(1),
                replace_eff=((old[0]+old[2]+new)/3).argmax(1),
                equal_four=((old.sum(0)+new)/4).argmax(1))


def main(audit_only):
    info, y, fold, groups, _ = dataset()
    rows = json.loads((PILOT / "development.json").read_text())[:len(y)]
    origins = np.array([r["origin"] for r in rows])
    old = previous(info, fold, y)
    shared, details = describe(y, groups, origins, old)
    if audit_only:
        details["medians"] = diagnostics(info, rows, y, fold, old, shared)
        (OUT / "errors.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")
        print(json.dumps(details))
        return
    plan = json.loads((OUT / "recipe.json").read_text())
    if plan["inputs"]["manifest"] != info["manifest"] or plan["primary"] != "equal_four":
        raise ValueError("Mismatched experiment")
    preds = variants(old, scores(fold))
    comparison = summarize(y, preds, fold, groups, origins, reference="phase5")
    for name, pred in preds.items():
        comparison[name]["recovered_shared"] = int(sum(shared & (y == pred)))
        comparison[name]["remaining_shared_matrix"] = confusion_matrix(
            y[shared], pred[shared], labels=range(len(CLASS_NAMES))).tolist()
        for origin, source in comparison[name]["sources"].items():
            source["recovered_shared"] = int(sum(shared & (origins == origin) & (y == pred)))
        print(name, comparison[name]["correct"], comparison[name]["accuracy"],
              comparison[name]["recovered_shared"], flush=True)
    report = dict(manifest=info["manifest"], classes=CLASS_NAMES, primary=plan["primary"],
                  groups=len(set(groups)), test_scored=False, all_patient_ids_verified=False,
                  design_informed_by_prior_errors=True, shared=int(shared.sum()), models=comparison,
                  eff320_vs_eff224=paired(y, preds["eff224"], preds["eff320"], groups))
    np.savez(WEIGHTS / "oof.npz", labels=y, fold=fold, shared=shared, **preds)
    with (ROOT / "review.csv").open(encoding="utf-8") as src:
        review = list(csv.DictReader(src))
    np.testing.assert_array_equal([int(r["index"]) for r in review], np.flatnonzero(shared))
    with (ROOT / "review_after.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*review[0], "eff320", "replace_eff", "equal_four", "fixed"])
        writer.writeheader()
        for row in review:
            i = int(row["index"])
            for name in ("eff320", "replace_eff", "equal_four"):
                row[name] = CLASS_NAMES[preds[name][i]]
            row["fixed"] = int(preds["equal_four"][i] == y[i])
            writer.writerow(row)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    main(parser.parse_args().audit_only)
