"""Compare each isolated change with the control and evaluate the medical ensemble."""
import csv
import json

import numpy as np
from scipy.special import softmax

from backend.config import CLASS_NAMES
from training.grouped_pilot import FOLDS, PILOT
from training.phase5_data import dataset
from training.phase5_report import paired, summarize
from training.phase6_report import previous
from training.phase7_audit import target_mask
from training.phase7_data import OUT, ROOT, SIZES, WEIGHTS
from training.phase7_weights import checkpoint
from training.prepare import file_digest

CONDITIONS = [*SIZES, "rad"]


def read_scores(name, y, fold):
    logs = json.loads((OUT / f"{name}.json").read_text())
    recipe = file_digest(OUT / "recipe.json")
    if len(logs) != FOLDS:
        raise ValueError("Incomplete folds")
    probs = np.zeros((len(y), len(CLASS_NAMES)))
    for k, meta in enumerate(logs):
        ids = np.flatnonzero(fold == k)
        if (meta["name"] != name or meta["fold"] != k or meta["recipe"] != recipe or
                meta["count"] != len(ids) or meta["verified"] != 24):
            raise ValueError("Incorrect run or fold")
        folder = WEIGHTS / name
        for ext in ("npz", "weights.h5"):
            path = folder / f"fold-{k}.{ext}"
            if file_digest(path) != meta["files"][path.name]:
                raise ValueError("Changed checkpoint or predictions")
        with np.load(folder / f"fold-{k}.npz") as data:
            np.testing.assert_array_equal(ids, data["indices"])
            logits = data["logits"].astype(np.float64)
            probs[ids] = softmax(logits, axis=1)
            if int(sum(logits.argmax(1) == y[ids])) != meta["correct"]:
                raise ValueError("Incorrect prediction count")
    np.testing.assert_allclose(probs.sum(1), 1)
    return probs


def evaluate():
    info, y, fold, groups, _ = dataset()
    plan = json.loads((OUT / "recipe.json").read_text())
    if (plan["inputs"]["manifest"] != info["manifest"] or plan["labels"] != CLASS_NAMES
            or plan["primary"] != "phase5_plus_rad"):
        raise ValueError("Unexpected recipe")
    rows = json.loads((PILOT / "development.json").read_text())[:len(y)]
    origins = np.array([row["origin"] for row in rows])
    old = previous(info, fold, y)
    target = target_mask(y, old)
    models = {name: read_scores(name, y, fold) for name in CONDITIONS}
    models["phase5"] = old.mean(0)
    models["phase5_plus_rad"] = (old.sum(0) + models["rad"])/4
    preds = {name: p.argmax(1) for name, p in models.items()}
    metrics = summarize(y, preds, fold, groups, origins, reference="phase5")
    for name, pred in preds.items():
        m = metrics[name]
        recovered = target & (pred == y)
        m["corrected_82"] = int(sum(recovered))
        m["corrected_by_label"] = {CLASS_NAMES[k]: int(sum(recovered & (y == k))) for k in range(2)}
        m["still_swapped_82"] = int(sum(target & (pred == 1-y)))
        if name in CONDITIONS and name != "control":
            m["vs_control"] = paired(y, preds["control"], pred, groups)
        print(name, m["correct"], round(m["accuracy"]*100, 3), m["corrected_82"])
    with (ROOT / "audit.csv").open(encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    np.testing.assert_array_equal([int(r["index"]) for r in cases], np.flatnonzero(target))
    with (ROOT / "review_after.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*cases[0], *CONDITIONS, "phase5_plus_rad"])
        writer.writeheader()
        for row in cases:
            i = int(row["index"])
            if row["path"] != rows[i]["path"] or row["label"] != CLASS_NAMES[y[i]]:
                raise ValueError("Case mismatch")
            writer.writerow(dict(row, **{k: CLASS_NAMES[p[i]] for k, p in preds.items()}))
    report = dict(manifest=info["manifest"], groups=len(set(groups)), classes=CLASS_NAMES,
                  primary=plan["primary"], radimagenet_weights_sha256=file_digest(checkpoint()),
                  test_scored=False, all_patient_ids_verified=False,
                  shared_swaps=int(sum(target)), models=metrics)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    evaluate()
