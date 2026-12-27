"""Five independent fine-tuning runs and a direct image check of every saved network."""
import json

import numpy as np
import tensorflow as tf

from backend.config import CLASS_NAMES
from training.finetune import configure
from training.grouped_pilot import FOLDS
from training.phase5 import predict_views, trainer
from training.phase5_data import SEED, VIEWS, dataset
from training.phase6_data import OUT, ROOT, SIZE, WEIGHTS, images
from training.phase6_gpu import CUT, network
from training.prepare import file_digest

PLAN = dict(model="efficientnet_v2_b0", cut=CUT, size=SIZE, seed=SEED, views=VIEWS,
            head_epochs=10, head_batch=128, head_lr=.003, fine_epochs=5, fine_batch=48,
            fine_lr=.00007, labels=CLASS_NAMES, primary="equal_four", folds=FOLDS)


def train():
    info, y, fold, _, _ = dataset()
    raw = images(info, len(y))
    ready = json.loads((ROOT / "ready.json").read_text())
    if (ready["manifest"] != info["manifest"] or ready["cut"] != CUT or
            ready["inputs"] != file_digest(ROOT / "inputs.json")):
        raise ValueError("Feature provenance mismatch")
    OUT.mkdir(exist_ok=True, parents=True)
    lock = OUT / "recipe.json"
    recipe = dict(**PLAN, inputs=json.loads((ROOT / "inputs.json").read_text()))
    if lock.exists() and json.loads(lock.read_text()) != recipe:
        raise ValueError("Recipe changed")
    lock.write_text(json.dumps(recipe, indent=2) + "\n")
    configure(SEED)
    _, _, head, tune, full = network()
    initial = tune.get_weights()

    def feature(kind):
        arrays = []
        for view in range(VIEWS):
            path = ROOT / f"{kind}{view}.npy"
            if file_digest(path) != ready["files"][path.name]:
                raise ValueError("Changed feature file")
            arrays.append(np.load(path, mmap_mode="r"))
        with tf.device("/GPU:0"):
            return tf.constant(np.concatenate(arrays))

    x, pools = feature("block"), feature("pool")
    labels = np.tile(y, VIEWS)
    fit_head, fit_tune = trainer(head, PLAN["head_lr"]), trainer(tune, PLAN["fine_lr"])

    @tf.function(input_signature=[tf.TensorSpec([None, SIZE, SIZE, 1], tf.uint8)])
    def forward(batch):
        return full(tf.image.grayscale_to_rgb(tf.cast(batch, tf.float32)), training=False)

    for k in range(FOLDS):
        run = WEIGHTS / f"fold-{k}"
        run.mkdir(exist_ok=True, parents=True)
        record = OUT / f"fold-{k}.json"
        # A fresh checkout contains the summary without either local artifact.
        if record.exists() and any((run / f).exists() for f in ("model.weights.h5", "scores.npz")):
            for file, sha in json.loads(record.read_text())["files"].items():
                if file_digest(run / file) != sha:
                    raise ValueError("Changed output")
            continue
        tune.set_weights(initial)
        ids = np.flatnonzero(np.tile(fold != k, VIEWS)).astype("int32")
        valid = np.flatnonzero(fold == k).astype("int32")
        seed = SEED + 10*k
        print("Fold", k+1, "train", len(ids)//VIEWS, "validate", len(valid), flush=True)
        history = dict(head=fit_head(pools, ids, labels, PLAN["head_epochs"],
                                     PLAN["head_batch"], seed, "head"))
        history["fine"] = fit_tune(x, ids, labels, PLAN["fine_epochs"],
                                   PLAN["fine_batch"], seed+1, "fine")
        logits = predict_views(tune, x, valid, len(y))
        if not np.isfinite(logits).all():
            raise ValueError("Invalid scores")
        checkpoint = run / "model.weights.h5"
        full.save_weights(checkpoint)
        tune.set_weights(initial)
        full.load_weights(checkpoint)
        batch = tf.constant(raw[valid[:24]])
        checked = (forward(batch) + forward(tf.reverse(batch, [2]))).numpy() / 2.
        np.testing.assert_array_equal(checked.argmax(1), logits[:24].argmax(1))
        np.savez(run / "scores.npz", indices=valid, logits=logits)
        files = {f: file_digest(run / f) for f in (checkpoint.name, "scores.npz")}
        accuracy = float(np.mean(logits.argmax(1) == y[valid]))
        result = dict(fold=k, train=len(ids)//VIEWS, count=len(valid), accuracy=accuracy,
                      history=history, files=files, verified_labels=len(checked),
                      max_logit_difference=float(np.max(np.abs(checked-logits[:24]))))
        record.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Verified fold", k+1, "accuracy", accuracy, flush=True)


if __name__ == "__main__":
    train()
