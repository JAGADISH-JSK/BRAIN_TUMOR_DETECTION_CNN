"""Select a classifier on validation macro F1, then evaluate the locked model."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from backend.config import CLASS_NAMES


def transform(x, mid_weight):
    parts = []
    for block, weight in zip(np.split(np.sqrt(np.maximum(x, 0)), [1024], axis=1),
                             [mid_weight, 1 - mid_weight]):
        parts.append(block * np.sqrt(weight) / np.maximum(
            np.linalg.norm(block, axis=1, keepdims=True), 1e-8))
    return np.concatenate(parts, axis=1).astype("float32")


def kernel(dot, gamma):
    return dot if gamma == 0 else np.exp(gamma * (dot - 1))


def train_svm(gram, y, cost, groups):
    # Retain mirrored views, with equal total weight for each group within a class.
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1. / counts[inverse]
    dual = np.zeros((len(y), len(CLASS_NAMES)))
    bias = np.zeros(len(CLASS_NAMES))
    for i in range(len(CLASS_NAMES)):
        positive = y == i
        factors = np.where(positive, weights[positive].sum(), weights[~positive].sum())
        svm = SVC(kernel="precomputed", C=cost)
        svm.fit(gram, positive, sample_weight=weights * weights.sum() / (2 * factors))
        dual[svm.support_, i] = svm.dual_coef_[0]
        bias[i] = svm.intercept_[0]
    return dual.astype("float32"), bias.astype("float32")


def calibrate(scores, y):
    def nll(temp):
        return -log_softmax(scores / temp, axis=1)[np.arange(len(y)), y].mean()

    temp = float(minimize_scalar(nll, bounds=(.03, 5), method="bounded").x)
    probs = softmax(scores / temp, axis=1)
    entropy = -(probs * np.log(np.maximum(probs, 1e-12))).sum(1) / np.log(probs.shape[1])
    # Flag the top 10% most uncertain validation outputs. No accuracy guarantee.
    return temp, float(np.quantile(entropy, .90))


def metrics(y, scores, temp, threshold):
    probs = softmax(scores / temp, axis=1)
    pred = probs.argmax(1)
    entropy = -(probs * np.log(np.maximum(probs, 1e-12))).sum(1) / np.log(probs.shape[1])
    keep = entropy <= threshold
    report = classification_report(y, pred, labels=range(len(CLASS_NAMES)),
                                   target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    return dict(count=len(y), accuracy=float(np.mean(pred == y)),
                macro_f1=report["macro avg"]["f1-score"],
                per_class={name: report[name] for name in CLASS_NAMES},
                matrix=confusion_matrix(y, pred, labels=range(len(CLASS_NAMES))).tolist(),
                coverage=float(keep.mean()),
                unflagged_accuracy=float(np.mean(pred[keep] == y[keep])) if keep.any() else None)


def fit(folder):
    features = np.load(folder / "features.npz")
    data = dict(np.load(folder / "split.npz"))
    if not np.array_equal(data["paths"], features["paths"]):
        raise ValueError("Image inventory changed. Re-run audit and extraction.")
    x, y = features["x"], data["labels"]
    train, val, test = data["train"], data["validation"], data["test"]
    for ids, other in [(train, val), (train, test), (val, test)]:
        for keys in [data["groups"], features["hashes"]]:
            if np.intersect1d(keys[ids], keys[other]).size:
                raise ValueError("Split overlap detected")
    groups = data["groups"]
    train = np.flatnonzero(np.isin(groups, groups[train]))
    best, trials = None, []
    for mid in [0., .5, .85]:
        refs = transform(x[train], mid)
        gram = refs @ refs.T
        query = transform(x[val], mid) @ refs.T
        for gamma, cost in [(0., 2.), (2., 5.), (5., 5.)]:
            dual, bias = train_svm(kernel(gram, gamma), y[train], cost, groups[train])
            scores = kernel(query, gamma) @ dual + bias
            pred = scores.argmax(1)
            key = (float(f1_score(y[val], pred, average="macro")), float(np.mean(pred == y[val])))
            trial = dict(mid=mid, gamma=gamma, cost=cost, macro_f1=key[0], accuracy=key[1])
            print(trial, flush=True)
            trials.append(trial)
            if best is None or key > best[0]:
                best = (key, trial, scores)
    _, selected, validation = best
    temp, threshold = calibrate(validation, y[val])
    # Refit the locked configuration on all eligible training examples.
    ids = np.flatnonzero(np.isin(groups, groups[np.concatenate([train, val])]))
    mid, gamma = selected["mid"], selected["gamma"]
    refs = transform(x[ids], mid)
    dual, bias = train_svm(kernel(refs @ refs.T, gamma), y[ids], selected["cost"], groups[ids])
    support = np.any(dual != 0, axis=1)
    refs, dual = refs[support], dual[support]
    np.savez(folder / "head.npz", refs=refs, dual=dual, bias=bias,
             mid=mid, gamma=gamma, temp=temp, threshold=threshold, classes=CLASS_NAMES)
    scores = kernel(transform(x[test], mid) @ refs.T, gamma) @ dual + bias
    _, unique = np.unique(data["groups"][test], return_index=True)
    report = dict(model="ResNet50V2 + SVM", classes=CLASS_NAMES,
                  train=len(train), validation=len(val), refit=len(ids),
                  excluded_overlap=len(data["overlap"]), excluded_total=len(y)-len(test)-len(ids),
                  selected=selected, temperature=temp, threshold=threshold, trials=trials,
                  test=metrics(y[test], scores, temp, threshold),
                  distinct_test=metrics(y[test][unique], scores[unique], temp, threshold))
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights/research"))
    with threadpool_limits(limits=4):
        fit(parser.parse_args().output)
