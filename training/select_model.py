"""Lock the validation winner, calibrate its scores, then evaluate on the reserved test split."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from tensorflow import keras

from backend.config import CLASS_NAMES
from training.finetune import OUTPUT, configure, infer, rank
from training.fit import calibrate, metrics
from training.inputs import BACKBONES, DEFAULT_INPUTS
from training.prepare import file_digest, verify


def read_candidates(folder, output):
    manifest = file_digest(folder / "manifest.csv")
    candidates = {}
    for name in BACKBONES:
        run = output / name
        info = json.loads((run / "validation.json").read_text())
        if (info["manifest"] != manifest or info["classes"] != CLASS_NAMES or
                info["backbone"] != name or info["checkpoint_sha256"] != file_digest(run / "best.keras")):
            raise ValueError(f"Incorrect checkpoint or data for {name}")
        candidates[name] = info
    return candidates


def nll(logits, y, temperature):
    return float(-log_softmax(logits / temperature, axis=1)[np.arange(len(y)), y].mean())


def evaluate(folder, output, results):
    path = results / "report.json"
    if path.exists():
        raise FileExistsError(f"Already evaluated. See {path}")
    verify(folder)
    candidates = read_candidates(folder, output)
    name = max(candidates, key=lambda key: rank(candidates[key]["validation"]))
    results.mkdir(parents=True, exist_ok=True)
    selection = dict(selected=name, candidates=candidates)
    lock = results / "selection.json"
    if lock.exists() and json.loads(lock.read_text()) != selection:
        raise ValueError("Selection has already been locked for a different experiment.")
    lock.write_text(json.dumps(selection, indent=2) + "\n")
    for key in candidates:
        (results / f"{key}.json").write_bytes((output / key / "history.json").read_bytes())
    print("Locked validation winner:", name, flush=True)
    configure(candidates[name]["seed"])
    checkpoint = output / name / "best.keras"
    model = keras.models.load_model(checkpoint, compile=False)
    batch = candidates[name]["batch"]
    cal, cy = infer(model, "calibration", name, folder, batch)
    temperature, threshold = calibrate(cal.astype(np.float64), cy)
    scoring = dict(backbone=name, classes=CLASS_NAMES, temperature=temperature, threshold=threshold,
                   checkpoint_sha256=candidates[name]["checkpoint_sha256"],
                   preprocessing="densenet" if name == "densenet121" else "rgb_0_255",
                   resize="training.prepare.decode", output="logits")
    (checkpoint.parent / "scoring.json").write_text(json.dumps(scoring, indent=2) + "\n")
    print("Calibration complete", temperature, threshold, flush=True)
    test, ty = infer(model, "test", name, folder, batch)
    summary = json.loads((folder / "summary.json").read_text())
    if len(ty) != summary["totals"]["test"] or len(cy) != summary["totals"]["calibration"]:
        raise ValueError("Unexpected number of held-out records")
    report = dict(**scoring, splits=summary["totals"], manifest=candidates[name]["manifest"],
                  validation={key: row["validation"] for key, row in candidates.items()},
                  calibration_nll_before=nll(cal, cy, 1.), calibration_nll_after=nll(cal, cy, temperature),
                  test=metrics(ty, test.astype(np.float64), temperature, threshold),
                  test_nll=nll(test, ty, temperature),
                  patient_independence_verified=False)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--results", type=Path, default=Path("results/transfer-v1"))
    args = parser.parse_args()
    evaluate(args.folder, args.output, args.results)
