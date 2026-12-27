"""Reproduce v1 scores and measure the errors by source dimensions."""
import csv
import json
from pathlib import Path

import numpy as np
from backend.config import CLASS_NAMES
from training.kaggle_v2 import PREPARED
from training.prepare import file_digest, verify

RESULTS = Path("results/transfer-v2")
OUTPUT = Path("weights/transfer-v2")
BASE = Path("results/transfer-v1/report.json")


def records(split):
    with (PREPARED / f"{split}.csv").open() as f:
        rows = list(csv.DictReader(f))
    y = np.array([CLASS_NAMES.index(r["label"]) for r in rows])
    standard = np.array([r["width"] == r["height"] == "512" for r in rows])
    return y, standard


def breakdown(split, pred=None):
    y, standard = records(split)
    result = {}
    for name, mask in [("512_square", standard), ("other", ~standard)]:
        result[name] = {}
        for i, label in enumerate(CLASS_NAMES):
            subset = mask & (y == i)
            row = {"count": int(subset.sum())}
            if pred is not None:
                row.update(correct=int(sum(pred[subset] == i)),
                           predicted_no_tumor=int(sum(pred[subset] == CLASS_NAMES.index("notumor"))))
            result[name][label] = row
    return result


def audit():
    from tensorflow import keras
    from training.finetune import configure, infer
    from sklearn.metrics import confusion_matrix
    verify(PREPARED)
    info = json.loads(BASE.read_text())
    path = Path("weights/transfer-v1") / info["backbone"] / "best.keras"
    assert info["manifest"] == file_digest(PREPARED / "manifest.csv")
    assert file_digest(path) == info["checkpoint_sha256"]
    configure(42)
    model = keras.models.load_model(path, compile=False)
    RESULTS.mkdir(exist_ok=True, parents=True)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    result = {"train": breakdown("train")}
    for split in ("validation", "test"):
        logits, y = infer(model, split, info["backbone"], PREPARED, 16)
        pred = logits.argmax(1)
        np.testing.assert_array_equal(y, records(split)[0])
        if split == "test":
            np.testing.assert_array_equal(confusion_matrix(y, pred), info["test"]["matrix"])
            np.save(OUTPUT / "baseline.npy", pred)
        result[split] = breakdown(split, pred)
    (RESULTS / "baseline.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    audit()
