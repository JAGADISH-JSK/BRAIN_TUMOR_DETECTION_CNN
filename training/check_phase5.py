"""Verify every serialized pair on an original validation batch, without training."""
import json

import numpy as np
import tensorflow as tf

from backend.config import IMG_SIZE
from training.finetune import build, configure
from training.grouped_pilot import FOLDS, PILOT
from training.phase5_data import RESULTS, SEED, WEIGHTS, dataset
from training.phase5_report import route
from training.prepare import file_digest
from training.robust import inputs, normalize


def verify():
    info, y, fold, _, _ = dataset()
    path = PILOT / "development.bin"
    if file_digest(path) != info["data"]:
        raise ValueError("Development data changed")
    configure(SEED)
    plan = json.loads((RESULTS / "recipe.json").read_text())
    images = np.memmap(path, mode="r", dtype=np.uint8, shape=(len(y), IMG_SIZE, IMG_SIZE, 3))
    prefix, frozen_tail, _, _, _ = build("densenet121")
    records = []
    for k in range(FOLDS):
        run = WEIGHTS / f"fold-{k}"
        meta = json.loads((RESULTS / f"fold-{k}.json").read_text())
        for file, sha in meta["files"].items():
            if file_digest(run / file) != sha:
                raise ValueError("Artifact mismatch")
        model = tf.keras.models.load_model(run / "main.keras", compile=False)
        binary = tf.keras.models.load_model(run / "pair.keras", compile=False)
        with np.load(run / "scores.npz") as data:
            rows = np.flatnonzero(fold == k)[:12]
            np.testing.assert_array_equal(rows, data["indices"][:12])
            original, pair = data["primary"][:12], data["binary"][:12]
        x = inputs(normalize(images[rows]))
        logits, specialist = [], []
        for view in (x, tf.reverse(x, [2])):
            h = prefix(view, training=False)
            z = frozen_tail(h, training=False)
            mean, var = tf.nn.moments(tf.cast(h, tf.float32), axes=[1, 2])
            both = tf.concat([mean, tf.sqrt(var), tf.cast(z, tf.float32)], axis=1)
            features = tf.cast(tf.math.l2_normalize(tf.sqrt(tf.nn.relu(both)), 1) * 32., tf.float16)
            logits.append(model(view, training=False).numpy())
            specialist.append(binary(features, training=False).numpy())
        a, b = np.mean(logits, axis=0), np.mean(specialist, axis=0)
        weight = plan["specialist_weight"]
        np.testing.assert_array_equal(original.argmax(1), a.argmax(1))
        np.testing.assert_array_equal(pair.argmax(1), b.argmax(1))
        np.testing.assert_array_equal(route(original, pair, weight), route(a, b, weight))
        records.append(dict(fold=k, checked=len(rows), all_labels_match=True,
                            max_logit_difference=float(np.abs(a - original).max()),
                            max_binary_difference=float(np.abs(b - pair).max())))
        print("Reloaded", records[-1], flush=True)
        del model, binary
    (RESULTS / "reload.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    verify()
