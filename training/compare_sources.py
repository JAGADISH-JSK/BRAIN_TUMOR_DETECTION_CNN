"""Compare the same fixed SVM with and without BrTCMI in five grouped folds."""
import json

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from backend.config import CLASS_NAMES
from training.grouped_pilot import FOLDS, PILOT, RESULTS
from training.prepare import file_digest


def metrics(y, pred):
    matrix = confusion_matrix(y, pred, labels=range(len(CLASS_NAMES)))
    nt = CLASS_NAMES.index("notumor")
    return dict(count=len(y), correct=int(np.trace(matrix)), accuracy=float((pred == y).mean()),
                macro_f1=float(f1_score(y, pred, average="macro")),
                false_no_tumor=int(matrix[:, nt].sum() - matrix[nt, nt]),
                matrix=matrix.tolist())


def evaluate(kernel, y, fold, component, mode):
    pred = np.full(len(y), -1)
    scores = []
    extra = mode != "kaggle"
    adapted = mode == "source_aware"
    for k in range(FOLDS):
        valid = np.flatnonzero(fold == k)
        fit = np.flatnonzero((fold != k) & ((fold >= 0) | extra))
        if set(component[fit]) & set(component[valid]) or not len(valid):
            raise ValueError("Invalid folds")
        factors = np.ones(len(fit))
        if adapted:
            # Balance classes independently inside each training source.
            for is_external in (True, False):
                mask = (fold[fit] < 0) == is_external
                classes = y[fit][mask]
                factors[mask] = len(classes) / (len(CLASS_NAMES) * np.bincount(classes)[classes])
        clf = SVC(C=10., kernel="precomputed", class_weight=None if adapted else "balanced",
                  cache_size=256)
        clf.fit(kernel[np.ix_(fit, fit)], y[fit], sample_weight=factors)
        pred[valid] = clf.predict(kernel[np.ix_(valid, fit)])
        scores.append(metrics(y[valid], pred[valid]))
        print(mode, k, scores[-1]["accuracy"], flush=True)
    if not np.array_equal(pred >= 0, fold >= 0):
        raise ValueError("Incorrect validation coverage")
    return pred, scores


def compare():
    path = PILOT / "development.json"
    info = json.loads((RESULTS / "groups.json").read_text())
    rows = json.loads(path.read_text())
    with np.load(PILOT / "features.npz") as data:
        if str(data["manifest"]) != file_digest(path) or info["manifest"] != file_digest(path):
            raise ValueError("Feature manifest mismatch")
        x = data["x"]
    y = np.array([CLASS_NAMES.index(r["label"]) for r in rows])
    fold = np.array([r["fold"] for r in rows])
    component = np.array([r["component"] for r in rows])
    target = fold >= 0
    if not np.array_equal(target, [r["source"] == "kaggle" for r in rows]):
        raise ValueError("Unexpected external validation images")
    # RBF gamma 2 on L2-normalized embeddings.
    with threadpool_limits(limits=4):
        kernel = x @ x.T
        kernel -= 1.
        kernel *= 4.
        np.exp(kernel, out=kernel)
    result = {"manifest": info["manifest"], "classes": CLASS_NAMES,
              "dataset": "Kaggle development folds only", "test_scored": False}
    predictions = {}
    for name in ("kaggle", "with_brtcmi", "source_aware"):
        if name == "source_aware":
            # Equal parts shared and source-specific feature space (Daumé, 2007).
            kernel[target[:, None] != target[None, :]] *= .5
        pred, scores = evaluate(kernel, y, fold, component, name)
        predictions[name] = pred[target]
        result[name] = dict(**metrics(y[target], pred[target]), folds=scores)
        result[name]["by_source"] = {}
        for origin in sorted({r["origin"] for r in rows if r["source"] == "kaggle"}):
            mask = np.array([r.get("origin") == origin for r in rows])
            result[name]["by_source"][origin] = dict(count=int(mask.sum()),
                                                     correct=int(sum(y[mask] == pred[mask])))
    old = predictions["kaggle"]
    truth = y[target]
    for name in ("with_brtcmi", "source_aware"):
        new = predictions[name]
        result[name]["paired"] = dict(
            corrected=int(sum((old != truth) & (new == truth))),
            regressed=int(sum((old == truth) & (new != truth))),
            accuracy_change_pp=100 * float((new == truth).mean() - (old == truth).mean()))
    np.savez(PILOT / "predictions.npz", y=truth, fold=fold[target], **predictions)
    (RESULTS / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["source_aware"]["paired"])


if __name__ == "__main__":
    compare()
