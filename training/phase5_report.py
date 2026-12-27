"""Paired out-of-fold results for the Kaggle development benchmark."""
import json

import numpy as np

from backend.config import CLASS_NAMES
from training.compare_sources import metrics
from training.grouped_pilot import FOLDS, PILOT
from training.phase5_data import RESULTS, WEIGHTS, dataset
from training.prepare import file_digest


def route(primary, binary, weight):
    """Only resolve the two tumor subtypes when the primary network predicts either."""
    if primary.shape != (len(primary), 4) or binary.shape != (len(primary), 2):
        raise ValueError("Unexpected logit dimensions")
    if not (0 <= weight <= 1 and np.isfinite(primary).all() and np.isfinite(binary).all()):
        raise ValueError("Invalid scores or weight")
    result = primary.argmax(1)
    mask = result < 2
    blended = (1 - weight) * primary[mask, :2] + weight * binary[mask]
    result[mask] = blended.argmax(1)
    return result


def paired(y, before, after, groups):
    diff = (after == y).astype(int) - (before == y).astype(int)
    _, ids = np.unique(groups, return_inverse=True)
    size, change = np.bincount(ids), np.bincount(ids, weights=diff)
    rng = np.random.default_rng(42)
    draws = rng.integers(len(size), size=(5000, len(size)))
    delta = change[draws].sum(1) / size[draws].sum(1)
    return dict(corrected=int(sum(diff == 1)), regressed=int(sum(diff == -1)),
                accuracy_change_pp=float(100 * diff.mean()),
                grouped_bootstrap_95_pp=np.percentile(100 * delta, [2.5, 97.5]).tolist())


def summarize(y, preds, fold, groups, origins, reference="baseline"):
    report = {}
    for name, pred in preds.items():
        entry = metrics(y, pred)
        m = np.asarray(entry["matrix"])
        entry["recall"] = dict(zip(CLASS_NAMES, (m.diagonal() / m.sum(1)).tolist()))
        entry["glioma_meningioma_swaps"] = int(m[0, 1] + m[1, 0])
        entry["fold_accuracy"] = [float((pred[fold == k] == y[fold == k]).mean()) for k in range(FOLDS)]
        entry["sources"] = {}
        for origin in np.unique(origins):
            mask = origins == origin
            entry["sources"][str(origin)] = dict(count=int(mask.sum()),
                                                 correct=int(sum(pred[mask] == y[mask])))
        if name != reference:
            entry[f"vs_{reference}"] = paired(y, preds[reference], pred, groups)
        report[name] = entry
    return report


def evaluate():
    info, y, fold, groups, baseline = dataset()
    plan = json.loads((RESULTS / "recipe.json").read_text())
    if info["manifest"] != plan["manifest"]:
        raise ValueError("Wrong cohort")
    origins = np.array([r["origin"] for r in json.loads((PILOT / "development.json").read_text())[:len(y)]])
    preds = {"baseline": baseline, "finetuned": np.full_like(y, -1), "combined": np.full_like(y, -1)}
    for k in range(FOLDS):
        record = json.loads((RESULTS / f"fold-{k}.json").read_text())
        run = WEIGHTS / f"fold-{k}"
        for filename, sha in record["files"].items():
            if file_digest(run / filename) != sha:
                raise ValueError(f"Checkpoint or score mismatch in fold {k}")
        with np.load(run / "scores.npz") as saved:
            rows = np.flatnonzero(fold == k)
            np.testing.assert_array_equal(saved["indices"], rows)
            primary, binary = saved["primary"], saved["binary"]
            preds["finetuned"][rows] = primary.argmax(1)
            preds["combined"][rows] = route(primary, binary, plan["specialist_weight"])
    if any((p < 0).any() for p in preds.values()):
        raise ValueError("Missing predictions")
    report = dict(classes=CLASS_NAMES, manifest=plan["manifest"], test_scored=False,
                  all_patient_ids_verified=False, groups=len(set(groups)),
                  specialist_effect=paired(y, preds["finetuned"], preds["combined"], groups),
                  **summarize(y, preds, fold, groups, origins))
    (RESULTS / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    evaluate()
