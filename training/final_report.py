"""Reconstruct paired out-of-fold comparisons for the high-resolution models."""
import csv
import json

import numpy as np
from scipy.special import softmax

from backend.config import CLASS_NAMES
from training.final_data import GRID, OUT, ROOT, WEIGHTS, load_targets
from training.final_plan import PLAN
from training.grouped_pilot import PILOT
from training.phase5_data import dataset
from training.phase5_report import paired, summarize
from training.prepare import file_digest
from training.region_plan import BACKBONES, partition
from training.region_report import OUT as PREVIOUS, WEIGHTS as PRIOR_WEIGHTS
from training.region_sources import ROOT as PRIOR_ROOT

STAGES = ("frozen", "tuned")


def prior(y, fold, info):
    report = json.loads((PREVIOUS / "report.json").read_text())
    if report["manifest"] != info["manifest"] or report["classes"] != CLASS_NAMES:
        raise ValueError("Prior cohort mismatch")
    with np.load(PRIOR_WEIGHTS / "oof.npz") as f:
        np.testing.assert_array_equal(f["fold"], fold)
        np.testing.assert_array_equal(f["y"], y)
        p = f["equal"]
        np.testing.assert_allclose(p, np.mean([f[b] for b in BACKBONES], axis=0))
    m = np.zeros((4, 4), dtype=int)
    np.add.at(m, (y, p.argmax(1)), 1)
    np.testing.assert_array_equal(m, report["models"]["equal"]["matrix"])
    with (PRIOR_ROOT / "review_after.csv").open(encoding="utf-8") as f:
        indices = np.array([int(row["index"]) for row in csv.DictReader(f)])
    if len(np.unique(indices)) != 82 or m.trace() != 2743:
        raise ValueError("Incorrect previous benchmark")
    return p, indices


def read_member(name, y, fold, groups, masks):
    summary = json.loads((OUT / f"{name}.json").read_text())
    if (not summary["layers"][0].startswith(PLAN["fine"][name]["first"])
            or summary["parameters"] <= 0 or len(summary["folds"]) != PLAN["folds"]):
        raise ValueError("Backbone configuration mismatch")
    lock = file_digest(OUT / "recipe.json")
    cache = file_digest(ROOT / name / "ready.json")
    stages = {s: np.zeros((len(y), 4)) for s in STAGES}
    maps = {s: np.zeros_like(masks) for s in STAGES}
    for k, log in enumerate(summary["folds"]):
        fit, valid = partition(fold, groups, (k,))
        if (log["plan"] != lock or log["fold"] != k or log["name"] != name or
                log["cache"] != cache or log["train"] != len(fit) or log["count"] != len(valid)
                or log["verified"] != 12 or log["kernel_l2_change"] <= 0
                or log["supervised"] != np.count_nonzero(masks[fit].sum((1, 2)))):
            raise ValueError("Fold metadata mismatch")
        folder = WEIGHTS / name / str(k)
        for key in ("head.weights.h5", "tail.weights.h5", "frozen.weights.h5", "scores.npz"):
            if file_digest(folder / key) != log["files"][key]:
                raise ValueError(f"Changed fold artifact {folder / key}")
        with np.load(folder / "scores.npz") as f:
            np.testing.assert_array_equal(f["ids"], valid)
            for s in STAGES:
                logits = f[s].astype(float)
                if not np.isfinite(logits).all() or sum(logits.argmax(1) == y[valid]) != log[s+"_correct"]:
                    raise ValueError("Inconsistent scores")
                stages[s][valid] = softmax(logits, axis=1)
                maps[s][valid] = f[s+"_attention"]
    for s in STAGES:
        np.testing.assert_allclose(stages[s].sum(1), 1.)
        np.testing.assert_allclose(maps[s].sum((1, 2)), 1., atol=1e-5)
        if (maps[s] < 0).any():
            raise ValueError("Invalid attention")
    return stages, maps


def combine(previous, members):
    models = {"prior224": previous}
    share = PLAN["multiscale_share"]
    for s in STAGES:
        probs = [members[name][s] for name in BACKBONES]
        new = np.mean(probs, axis=0)
        models[s+"320"] = new
        models["multiscale_"+s] = share*new + (1-share)*previous
        models.update({f"{name}_{s}": p for name, p in zip(BACKBONES, probs)})
    return models


def locate(masks, centers, maps):
    valid = masks.sum((1, 2)) > 0
    peaks = maps[valid].reshape(sum(valid), -1).argmax(1)
    i, j = np.unravel_index(peaks, (GRID, GRID))
    return dict(count=int(sum(valid)), peak_center_inside=int(sum(centers[valid][np.arange(len(i)), i, j])),
                peak_cell_overlaps=int(sum(masks[valid][np.arange(len(i)), i, j] > 0)))


def evaluate():
    info, y, fold, groups, _ = dataset()
    meta, masks, centers = load_targets(info, len(y))
    if json.loads((OUT / "recipe.json").read_text()) != dict(PLAN, manifest=info["manifest"], targets=meta["sha256"]):
        raise ValueError("Recipe mismatch")
    previous, cases = prior(y, fold, info)
    members, attention = {}, {}
    for name in BACKBONES:
        members[name], attention[name] = read_member(name, y, fold, groups, masks)
    probs = combine(previous, members)
    preds = {k: p.argmax(1) for k, p in probs.items()}
    maps = {s: np.mean([attention[name][s] for name in BACKBONES], axis=0) for s in STAGES}
    rows = json.loads((PILOT / "development.json").read_text())[:len(y)]
    origins = np.array([r["origin"] for r in rows])
    metrics = summarize(y, preds, fold, groups, origins, reference="prior224")
    for name, row in metrics.items():
        row["corrected_82"] = int(sum(preds[name][cases] == y[cases]))
        print(name, row["correct"], round(100*row["accuracy"], 3), row["false_no_tumor"], row["corrected_82"])
    report = dict(manifest=info["manifest"], classes=CLASS_NAMES, groups=len(set(groups)),
                  primary=PLAN["primary"], test_scored=False, all_patient_ids_verified=False,
                  fine_tuning_effect=paired(y, preds["frozen320"], preds["tuned320"], groups),
                  localization={s: locate(masks, centers, maps[s]) for s in STAGES}, models=metrics)
    np.savez(WEIGHTS / "oof.npz", fold=fold, y=y, frozen_attention=maps["frozen"],
             tuned_attention=maps["tuned"], **probs)
    with (ROOT / "review.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "source", "fold", "label", "shared_82", *preds])
        for i in range(len(y)):
            writer.writerow([i, rows[i]["path"], origins[i], fold[i], CLASS_NAMES[y[i]], int(i in cases),
                             *(CLASS_NAMES[p[i]] for p in preds.values())])
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    evaluate()
