"""Score one de-identified MRI slice locally using the selected research checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from tensorflow import keras

from backend.config import CLASS_NAMES
from training.inputs import preprocess
from training.prepare import decode, file_digest


def predict(image, folder, report):
    info = json.loads(report.read_text())
    run = folder / info["backbone"]
    path = run / "best.keras"
    scoring = json.loads((run / "scoring.json").read_text())
    if (file_digest(path) != info["checkpoint_sha256"] or info["classes"] != CLASS_NAMES
            or any(info[k] != v for k, v in scoring.items())):
        raise ValueError("Checkpoint, classes or calibration differ from the evaluation report.")
    _, _, rgb = decode(image.read_bytes())
    model = keras.models.load_model(path, compile=False)
    if info.get("inference") == "mean_logits_horizontal_flip":
        from training.robust import predict_logits
        if info["preprocessing"] != "grayscale_p995_densenet" or info["backbone"] != "densenet121":
            raise ValueError("Unexpected v2 preprocessing.")
        output = predict_logits(model, rgb[None])
    elif "inference" not in info and info["preprocessing"] in ("densenet", "rgb_0_255"):
        output = model(preprocess(rgb[None], info["backbone"]), training=False)
    else:
        raise ValueError("Unsupported inference method.")
    logits = output.numpy()[0].astype(np.float64)
    if logits.shape != (len(CLASS_NAMES),) or not np.isfinite(logits).all():
        raise ValueError("Invalid model output")
    probs = softmax(logits / info["temperature"])
    entropy = float(-(probs * np.log(np.maximum(probs, 1e-12))).sum() / np.log(len(probs)))
    return dict(model=info["backbone"], label=CLASS_NAMES[probs.argmax()],
                scores=dict(zip(CLASS_NAMES, probs.tolist())), normalized_entropy=entropy,
                needs_review=entropy > info["threshold"],
                limitations="Research only. A slice prediction cannot diagnose or rule out a tumor.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Local JPEG or PNG")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    args.folder = args.folder or Path(f"weights/transfer-{args.version}")
    args.report = args.report or Path(f"results/transfer-{args.version}/report.json")
    print(json.dumps(predict(args.image, args.folder, args.report), indent=2, allow_nan=False))
