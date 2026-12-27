"""Rebuild each network and verify held-out labels from packed images after reloading."""
import argparse
import json

import numpy as np
import tensorflow as tf

from backend.config import IMG_SIZE
from training.ensemble_models import MODELS, network
from training.ensemble_report import OUTPUT, REPORTS, read_fold
from training.finetune import configure
from training.grouped_pilot import FOLDS, PILOT
from training.phase5_data import SEED, dataset
from training.prepare import file_digest
from training.robust import normalize


def verify(name):
    info, y, fold, _, _ = dataset()
    path = PILOT / "development.bin"
    if file_digest(path) != info["data"]:
        raise ValueError("Changed packed data")
    configure(SEED)
    _, _, _, tune, full = network(name)
    images = np.memmap(path, mode="r", dtype=np.uint8, shape=(len(y), IMG_SIZE, IMG_SIZE, 3))

    @tf.function(input_signature=[tf.TensorSpec([None, IMG_SIZE, IMG_SIZE, 3], tf.float32)])
    def forward(rgb):
        return full(rgb, training=False)

    records = []
    for k in range(FOLDS):
        ids = np.flatnonzero(fold == k)
        original, _ = read_fold(name, k, ids)
        tune.load_weights(OUTPUT / name / f"fold-{k}" / "tuned.weights.h5")
        rows = ids[:24]
        rgb = tf.image.grayscale_to_rgb(normalize(images[rows]) * 255.)
        outputs = (forward(rgb) + forward(tf.reverse(rgb, [2]))) / 2
        scores = outputs.numpy()
        reference = original[:len(rows)]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite scores")
        np.testing.assert_array_equal(scores.argmax(1), reference.argmax(1))
        records.append(dict(fold=k, count=len(rows), labels_match=True,
                            max_logit_difference=float(np.abs(scores-reference).max())))
        print("Reloaded", name, records[-1], flush=True)
    (REPORTS / name / "reload.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MODELS)
    verify(parser.parse_args().name)
