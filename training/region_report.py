"""Learn nonnegative ensemble weights using predictions nested inside each training fold."""
import csv
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from backend.config import CLASS_NAMES
from training.grouped_pilot import FOLDS, PILOT
from training.phase5_data import dataset
from training.phase5_report import paired, summarize
from training.phase6_report import previous
from training.phase7_audit import target_mask
from training.phase7_report import read_scores
from training.region_plan import BACKBONES, CONTROL, SPLITS, partition, recipe, split_id, targets
from training.region_sources import OUT, ROOT, WEIGHTS
from training.prepare import file_digest


def learn_weights(probs, y, penalty):
    """Fit a probability mixture to inner predictions only, with shrinkage toward uniform."""
    if (probs.ndim != 3 or len(y) != probs.shape[1] or not np.isfinite(probs).all()
            or (probs < 0).any() or not np.allclose(probs.sum(2), 1.)):
        raise ValueError("Invalid inner probabilities")
    correct = np.maximum(probs[:, np.arange(len(y)), y], 1e-12)
    start = np.full(len(probs), 1/len(probs))

    def objective(w):
        return -np.log(w @ correct).mean() + penalty*np.sum((w-start)**2)

    def gradient(w):
        return -(correct / (w @ correct)).mean(1) + 2*penalty*(w-start)

    fit = minimize(objective, start, jac=gradient, method="SLSQP", bounds=[(0, 1)]*len(start),
                   constraints={"type": "eq", "fun": lambda w: w.sum()-1},
                   options={"ftol": 1e-11, "maxiter": 300})
    if not fit.success or not np.isclose(fit.x.sum(), 1) or (fit.x < 0).any():
        raise ValueError("Ensemble optimization failed")
    return fit.x


def load_models(y, fold, groups, masks):
    predictions = {}
    for name in (*BACKBONES, CONTROL):
        control = name == CONTROL
        lock = OUT / ("control_recipe.json" if control else "recipe.json")
        checksum = file_digest(lock)
        if control and json.loads(lock.read_text())["mask_weight"] != 0:
            raise ValueError("Control must omit mask loss")
        logs = json.loads((OUT / f"{name}.json").read_text())
        folder = WEIGHTS / name
        for held, log in zip(SPLITS[:FOLDS] if control else SPLITS, logs, strict=True):
            train, ids = partition(fold, groups, held)
            suffix = split_id(held)
            supervised = 0 if control else sum(masks[train].sum((1, 2)) > 0)
            if (log["name"] != name or log["excluded"] != list(held) or
                    log["recipe"] != checksum or log["trained"] != len(train) or
                    log["count"] != len(ids) or log["supervised"] != supervised):
                raise ValueError("Run or supervision mismatch")
            files = [f"{suffix}.npz"]
            if len(held) == 1:
                files.append(f"{suffix}.weights.h5")
                if log["verified"] != 24:
                    raise ValueError("Unverified checkpoint")
            for key in files:
                if file_digest(folder / key) != log["files"][key]:
                    raise ValueError("Corrupt predictions or weights")
            with np.load(folder / files[0]) as data:
                np.testing.assert_array_equal(ids, data["ids"])
                logits, maps = data["logits"].astype(float), data["attention"]
            if (maps.shape != (len(ids), 7, 7) or not np.isfinite(logits).all()
                    or (maps < 0).any() or sum(logits.argmax(1) == y[ids]) != log["correct"]):
                raise ValueError("Incorrect scores")
            np.testing.assert_allclose(maps.sum((1, 2)), 1., atol=1e-5)
            predictions[name, held] = ids, softmax(logits, axis=1), maps
    return predictions


def inner_scores(outer, fold, records):
    # Each pair model excluded both this outer fold and the fold being scored.
    probs = np.full((len(BACKBONES), len(fold), 4), np.nan)
    for j in range(FOLDS):
        if j == outer:
            continue
        held = tuple(sorted((outer, j)))
        for b, name in enumerate(BACKBONES):
            ids, scores, _ = records[name, held]
            sel = fold[ids] == j
            np.testing.assert_array_equal(ids[sel], np.flatnonzero(fold == j))
            probs[b, ids[sel]] = scores[sel]
    if not np.isnan(probs[:, fold == outer]).all():
        raise ValueError("Outer rows in inner predictions")
    return probs[:, fold != outer]


def combine(y, fold, records, plan):
    probs = np.zeros((len(BACKBONES), len(y), 4))
    weighted = np.zeros((len(y), 4))
    attention = np.zeros((len(y), 7, 7))
    weights = []
    for k in range(FOLDS):
        p = inner_scores(k, fold, records)
        w = learn_weights(p, y[fold != k], plan["weight_penalty"])
        weights.append(w.tolist())
        for b, name in enumerate(BACKBONES):
            ids, scores, maps = records[name, (k,)]
            np.testing.assert_array_equal(ids, np.flatnonzero(fold == k))
            probs[b, ids] = scores
            weighted[ids] += w[b]*scores
            attention[ids] += w[b]*maps
    np.testing.assert_allclose(weighted.sum(1), 1)
    np.testing.assert_allclose(attention.sum((1, 2)), 1., atol=1e-5)
    return dict(**dict(zip(BACKBONES, probs)), equal=probs.mean(0), weighted=weighted), attention, weights


def localization(masks, centers, attention):
    area = masks.reshape(len(masks), -1)
    ids = np.flatnonzero(area.sum(1) > 0)
    peak = attention.reshape(len(masks), -1)[ids].argmax(1)
    inside = centers.reshape(len(masks), -1)[ids, peak]
    return dict(count=len(ids), peak_center_inside=int(sum(inside)),
                peak_cell_overlaps=int(sum(area[ids, peak] > 0)),
                fixed_center_inside=int(sum(centers[ids, 3, 3])),
                mean_fraction_covered=float(area[ids].mean()))


def evaluate():
    info, y, fold, groups, _ = dataset()
    meta, masks, centers = targets(info, len(y))
    plan = json.loads((OUT / "recipe.json").read_text())
    if plan != recipe(info, meta):
        raise ValueError("Unexpected recipe")
    records = load_models(y, fold, groups, masks)
    models, attention, weights = combine(y, fold, records, plan)
    models[CONTROL] = np.zeros_like(models["weighted"])
    dense_maps, control_maps = np.zeros_like(masks), np.zeros_like(masks)
    for k in range(FOLDS):
        ids, p, maps = records[CONTROL, (k,)]
        models[CONTROL][ids] = p
        control_maps[ids] = maps
        dense_maps[ids] = records[BACKBONES[0], (k,)][2]
    rows = json.loads((PILOT / "development.json").read_text())[:len(y)]
    origins = np.array([r["origin"] for r in rows])
    old = previous(info, fold, y)
    shared = target_mask(y, old)
    models["phase5"] = old.mean(0)
    models["prior"] = (old.sum(0)+read_scores("rad", y, fold))/4
    w = plan["prior_share"]
    for name in ["equal", "weighted"]:
        models["prior_plus_"+name] = w*models["prior"]+(1-w)*models[name]
    preds = {k: v.argmax(1) for k, v in models.items()}
    if sum(preds["prior"] == y) != 2648 or sum(shared) != 82:
        raise ValueError("Prior experiment mismatch")
    metrics = summarize(y, preds, fold, groups, origins, reference="prior")
    for name, pred in preds.items():
        entry = metrics[name]
        entry["corrected_82"] = int(sum(shared & (pred == y)))
        entry["still_swapped_82"] = int(sum(shared & (pred == 1-y)))
        print(name, entry["correct"], round(100*entry["accuracy"], 3), entry["false_no_tumor"],
              entry["corrected_82"])
    report = dict(manifest=info["manifest"], classes=CLASS_NAMES, groups=len(set(groups)),
                  primary=plan["primary"], test_scored=False, all_patient_ids_verified=False,
                  members=BACKBONES, weights=weights, mean_weights=np.mean(weights, 0).tolist(),
                  localization=localization(masks, centers, attention), models=metrics,
                  dense_localization=localization(masks, centers, dense_maps),
                  control_localization=localization(masks, centers, control_maps),
                  supervision_effect=paired(y, preds[CONTROL], preds[BACKBONES[0]], groups),
                  weighting_effect=paired(y, preds["equal"], preds["weighted"], groups),
                  weighting_effect_in_blend=paired(y, preds["prior_plus_equal"],
                                                   preds["prior_plus_weighted"], groups))
    np.savez(WEIGHTS / "oof.npz", y=y, fold=fold, attention=attention, **models)
    with (ROOT / "review_after.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "path", "fold", "label", "has_mask", *preds])
        for i in np.flatnonzero(shared):
            writer.writerow([i, rows[i]["path"], fold[i], CLASS_NAMES[y[i]], int(masks[i].any()),
                             *(CLASS_NAMES[p[i]] for p in preds.values())])
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    evaluate()
