"""Evaluate predeclared model averages on aligned out-of-fold predictions."""
import json

import numpy as np
from scipy.special import softmax

from backend.config import CLASS_NAMES
from training.grouped_pilot import FOLDS, PILOT
from training.phase5_data import RESULTS, WEIGHTS, dataset
from training.phase5_report import paired, route, summarize
from training.prepare import file_digest

REPORTS = RESULTS / "ensemble"
OUTPUT = WEIGHTS / "ensemble"
EFF = "efficientnet_v2_b0"
CONV = "convnext_tiny"
DENSE = "densenet121"
PREVIOUS = "dense_specialist"
PRIMARY = "three_backbones"
ROUTED = "three_with_specialist"


def read_fold(model, k, indices):
    is_dense = model == DENSE
    folder = RESULTS if is_dense else REPORTS / model
    run = (WEIGHTS if is_dense else OUTPUT / model) / f"fold-{k}"
    meta = json.loads((folder / f"fold-{k}.json").read_text())
    if (meta["fold"] != k or meta["count"] != len(indices)
            or meta.get("name", DENSE) != model):
        raise ValueError("Mismatched fold metadata")
    for name, sha in meta["files"].items():
        if file_digest(run / name) != sha:
            raise ValueError(f"Changed artifact {run / name}")
    with np.load(run / "scores.npz") as saved:
        np.testing.assert_array_equal(saved["indices"], indices)
        return saved["primary"], saved["binary"] if is_dense else None


def combine(dense, eff, conv, binary, weight):
    # Each input is already a two-orientation logit average for one held-out fold.
    logits = (dense, eff, conv)
    for x in logits:
        if x.shape != (len(dense), 4) or not np.isfinite(x).all():
            raise ValueError("Invalid class scores")
    probabilities = [softmax(x.astype(np.float64), axis=1) for x in logits]
    pooled = np.mean(probabilities, axis=0)
    preds = {name: x.argmax(1) for name, x in zip((DENSE, EFF, CONV), logits)}
    preds[PREVIOUS] = route(dense, binary, weight)
    preds["two_new"] = (probabilities[1] + probabilities[2]).argmax(1)
    preds[PRIMARY] = pooled.argmax(1)
    # Blend conditional probabilities over the two subtypes only.
    conditional = pooled[:, :2] / np.maximum(pooled[:, :2].sum(1, keepdims=True), 1e-30)
    pair = softmax(binary.astype(np.float64), axis=1)
    decision = ((1-weight) * conditional + weight * pair).argmax(1)
    preds[ROUTED] = np.where(preds[PRIMARY] < 2, decision, preds[PRIMARY])
    return preds


def predict(fold, recipe):
    results = {}
    covered = np.zeros(len(fold), dtype=np.int32)
    for k in range(FOLDS):
        ids = np.flatnonzero(fold == k)
        dense, binary = read_fold(DENSE, k, ids)
        eff, _ = read_fold(EFF, k, ids)
        conv, _ = read_fold(CONV, k, ids)
        predictions = combine(dense, eff, conv, binary, recipe["specialist_weight"])
        for name, pred in predictions.items():
            results.setdefault(name, np.full(len(fold), -1, dtype=np.int32))[ids] = pred
        covered[ids] += 1
    if not (covered == 1).all() or any((p < 0).any() for p in results.values()):
        raise ValueError("Incomplete or repeated validation predictions")
    return results


def evaluate():
    info, y, fold, groups, _ = dataset()
    recipe = json.loads((REPORTS / "recipe.json").read_text())
    prior = json.loads((RESULTS / "report.json").read_text())
    if (recipe["manifest"] != info["manifest"] or recipe["classes"] != CLASS_NAMES
            or prior["manifest"] != info["manifest"] or prior["classes"] != CLASS_NAMES
            or recipe["folds"] != FOLDS or recipe["vote"] != "mean_softmax"
            or recipe["primary"] != PRIMARY):
        raise ValueError("Incompatible protocol or image inventory")
    preds = predict(fold, recipe)
    origins = np.array([r["origin"] for r in json.loads((PILOT / "development.json").read_text())[:len(y)]])
    report = summarize(y, preds, fold, groups, origins, reference=PREVIOUS)
    for current, old in ((PREVIOUS, "combined"), (DENSE, "finetuned")):
        np.testing.assert_array_equal(report[current]["matrix"], prior[old]["matrix"])
    extra = paired(y, preds[PRIMARY], preds[ROUTED], groups)
    unique = np.stack([preds[k] == y for k in (DENSE, EFF, CONV)]).sum(0)
    result = dict(classes=CLASS_NAMES, manifest=info["manifest"], folds=FOLDS,
                  groups=len(set(groups)), test_scored=False, patient_ids_complete=False,
                  reference=PREVIOUS, primary=PRIMARY, models=report, specialist_effect=extra,
                  correct_backbone_count=np.bincount(unique, minlength=4).tolist())
    (REPORTS / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez(OUTPUT / "oof.npz", fold=fold, labels=y, **preds)
    for name, row in report.items():
        print(name, row["correct"], f'{row["accuracy"]:.2%}', f'{row["macro_f1"]:.2%}',
              row["false_no_tumor"], row["glioma_meningioma_swaps"])


if __name__ == "__main__":
    evaluate()
