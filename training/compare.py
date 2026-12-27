"""Compare the two serving paths on test groups absent from the original training folder."""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report

from backend.config import CLASS_NAMES, CLASS_NAMES_PATH, WEIGHTS_PATH
from backend.utils.preprocess import load_image
from training.fit import transform, kernel


def main():
    folder = Path("weights/research")
    raw = Path("prepared/kaggle/v2")
    if not raw.is_dir():
        raw = Path("data")
    split = dict(np.load(folder / "split.npz"))
    head = dict(np.load(folder / "head.npz"))
    features = dict(np.load(folder / "features.npz"))
    assert np.array_equal(split["paths"], features["paths"])
    assert json.loads(Path(CLASS_NAMES_PATH).read_text()) == head["classes"].tolist() == CLASS_NAMES
    test = split["test"]
    groups = split["groups"]
    ids = test[~np.isin(groups[test], groups[split["overlap"]])]
    x = transform(features["x"][ids], head["mid"])
    scores = kernel(x @ head["refs"].T, head["gamma"]) @ head["dual"] + head["bias"]
    legacy = tf.keras.models.load_model(WEIGHTS_PATH, compile=False)

    @tf.function(reduce_retracing=True)
    def forward(batch):
        return legacy(batch, training=False)

    outputs = []
    for start in range(0, len(ids), 24):
        batch = np.concatenate([load_image((raw / split["paths"][i]).read_bytes())[0]
                                for i in ids[start:start+24]])
        outputs.append(forward(batch).numpy())
    predictions = {"legacy": np.concatenate(outputs).argmax(1), "research": scores.argmax(1)}
    y = split["labels"][ids]
    result = {"count": len(ids)}
    for name, pred in predictions.items():
        result[name] = classification_report(y, pred, labels=range(4), target_names=CLASS_NAMES,
                                             output_dict=True, zero_division=0)
        print(name, len(y), accuracy_score(y, pred))
    Path("results/comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
