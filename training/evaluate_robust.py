"""Calibrate and compare the locked v2 network against v1 on the same benchmark."""
import json

import numpy as np
from sklearn.metrics import confusion_matrix
from tensorflow import keras

from backend.config import CLASS_NAMES
from training.finetune import configure
from training.fit import calibrate, metrics
from training.prepare import file_digest, verify
from training.robust import RUN, infer
from training.select_model import nll
from training.shift import BASE, OUTPUT, PREPARED, RESULTS, breakdown, records


def compare(y, before, after):
    def misses(pred):
        nt = CLASS_NAMES.index("notumor")
        return int(sum((pred == nt) & (y != nt)))

    return dict(corrected=int(sum((before != y) & (after == y))),
                regressed=int(sum((before == y) & (after != y))),
                both_wrong=int(sum((before != y) & (after != y))),
                both_correct=int(sum((before == y) & (after == y))),
                previous_false_no_tumor=misses(before), false_no_tumor=misses(after),
                accuracy_change_pp=100 * float((after == y).mean() - (before == y).mean()))


def evaluate():
    report = RESULTS / "report.json"
    if report.exists():
        raise FileExistsError(report)
    verify(PREPARED)
    v1 = json.loads(BASE.read_text())
    selected = json.loads((RESULTS / "selection.json").read_text())
    checkpoint = RUN / "best.keras"
    if (file_digest(checkpoint) != selected["checkpoint_sha256"]
            or selected["classes"] != CLASS_NAMES
            or selected["manifest"] != file_digest(PREPARED / "manifest.csv")
            or selected["manifest"] != v1["manifest"]):
        raise ValueError("Incompatible model or dataset")
    configure(selected["seed"])
    model = keras.models.load_model(checkpoint, compile=False)
    cy = records("calibration")[0]
    cal = infer(model, "calibration")
    temperature, threshold = calibrate(cal, cy)
    scoring = {k: selected[k] for k in ("backbone", "classes", "preprocessing", "inference",
                                      "checkpoint_sha256")}
    scoring.update(temperature=temperature, threshold=threshold,
                   resize="training.prepare.decode", output="logits")
    (RUN / "scoring.json").write_text(json.dumps(scoring, indent=2) + "\n")
    print("Calibration complete", temperature, threshold, flush=True)
    y = records("test")[0]
    before = np.load(OUTPUT / "baseline.npy")
    np.testing.assert_array_equal(confusion_matrix(y, before), v1["test"]["matrix"])
    test = infer(model, "test")
    np.save(OUTPUT / "test_logits.npy", test)
    pred = test.argmax(axis=1)
    results = dict(**scoring, splits=v1["splits"], manifest=selected["manifest"],
                   validation=selected["validation"], calibration_nll_before=nll(cal, cy, 1.),
                   calibration_nll_after=nll(cal, cy, temperature), test_nll=nll(test, y, temperature),
                   test=metrics(y, test, temperature, threshold), dimensions=breakdown("test", pred),
                   comparison=compare(y, before, pred), patient_independence_verified=False,
                   benchmark_reused_for_error_analysis=True)
    report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results["test"]))
    print(json.dumps(results["comparison"]))


if __name__ == "__main__":
    evaluate()
