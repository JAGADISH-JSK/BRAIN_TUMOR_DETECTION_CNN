"""Matched DenseNet121 comparisons. Run one condition per WSL GPU process."""
import argparse
import json
import time

import numpy as np
import tensorflow as tf

from backend.config import CLASS_NAMES
from training.finetune import configure, split_backbone
from training.grouped_pilot import FOLDS
from training.phase5 import predict_views, trainer
from training.phase5_data import SEED, dataset
from training.phase7_data import ROOT, OUT, SIZES, WEIGHTS
from training.prepare import file_digest
from training.robust import transform

CUT = "conv5_block12_concat"
VIEWS = 3
PLAN = dict(backbone="DenseNet121", cut=CUT, views=VIEWS, seed=SEED, head_epochs=10,
            fine_epochs=5, head_lr=.003, fine_lr=.00007, head_batch=128, fine_batch=48,
            folds=FOLDS, labels=CLASS_NAMES, primary="phase5_plus_rad")


def network(size, medical):
    weights = "imagenet"
    if medical:
        from training.phase7_weights import checkpoint
        weights = str(checkpoint())
    base = tf.keras.applications.DenseNet121(include_top=False, pooling="avg", weights=weights,
                                             input_shape=(size, size, 3))
    return split_backbone(base, "phase7_dense", CUT)


def normalize(x, medical):
    rgb = tf.image.grayscale_to_rgb(tf.cast(x, tf.float32) * 255.)
    if medical:
        # Follow the RadImageNet authors' Keras transfer pipeline.
        return tf.keras.applications.imagenet_utils.preprocess_input(rgb, mode="caffe") / 255.
    return tf.keras.applications.densenet.preprocess_input(rgb)


def extract(raw, prefix, tail, size, medical):
    @tf.function(input_signature=[tf.TensorSpec([None, size, size, 1], tf.uint8),
                                  tf.TensorSpec([2], tf.int32)])
    def forward(batch, key):
        x = tf.cast(batch, tf.float32) / 255.
        x = tf.case([(key[0] == 0, lambda: x), (key[0] == 1, lambda: tf.reverse(x, [2]))],
                    default=lambda: transform(x, key + [SEED, 0], size))
        h = prefix(normalize(x, medical), training=False)
        return h, tail(h, training=False)

    n = len(raw)
    features = np.empty((n*VIEWS, *prefix.output_shape[1:]), dtype=np.float16)
    pools = np.empty((n*VIEWS, tail.output_shape[-1]), dtype=np.float16)
    for v in range(VIEWS):
        for i in range(0, n, 32):
            h, p = forward(raw[i:i+32], tf.constant([v, i]))
            if "GPU:0" not in h.device or "GPU:0" not in p.device:
                raise RuntimeError("GPU extraction required")
            start = v*n+i
            features[start:start+len(h)] = h.numpy()
            pools[start:start+len(p)] = p.numpy()
        print("Extracted view", v+1, time.ctime(), flush=True)
    if not np.isfinite(pools).all():
        raise ValueError("Invalid activations")
    with tf.device("/GPU:0"):
        return tf.constant(features), tf.constant(pools)


def run(name):
    info, y, fold, _, _ = dataset()
    medical = name == "rad"
    kind = "control" if medical else name
    size = SIZES[kind]
    inputs = json.loads((ROOT / "inputs.json").read_text())
    path = ROOT / f"{kind}.bin"
    if (info["manifest"] != inputs["manifest"] or inputs["sizes"] != SIZES or
            file_digest(path) != inputs["hashes"][kind] or path.stat().st_size != len(y)*size**2):
        raise ValueError("Input manifest mismatch")
    raw = np.memmap(path, mode="r", dtype="uint8", shape=(len(y), size, size, 1))
    folder = WEIGHTS / name
    folder.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = dict(PLAN, inputs=inputs)
    lock = OUT / "recipe.json"
    if lock.exists() and json.loads(lock.read_text()) != plan:
        raise ValueError("Recipe changed")
    lock.write_text(json.dumps(plan, indent=2) + "\n")
    print("Starting", name, time.ctime(), flush=True)
    configure(SEED)
    prefix, tail, head, tune, full = network(size, medical)
    initial = tune.get_weights()
    train_head = trainer(head, PLAN["head_lr"])
    train_tail = trainer(tune, PLAN["fine_lr"])
    labels = np.tile(y, VIEWS)
    features = None
    logs = []

    @tf.function(input_signature=[tf.TensorSpec([None, size, size, 1], tf.uint8)])
    def forward(batch):
        return full(normalize(tf.cast(batch, tf.float32)/255., medical), training=False)

    for k in range(FOLDS):
        record = folder / f"fold-{k}.json"
        if record.exists():
            saved = json.loads(record.read_text())
            if saved["recipe"] != file_digest(lock):
                raise ValueError("Changed recipe")
            for file, checksum in saved["files"].items():
                if file_digest(folder / file) != checksum:
                    raise ValueError("Corrupt fold")
            logs.append(saved)
            continue
        if features is None:
            features, pools = extract(raw, prefix, tail, size, medical)
        ids = np.flatnonzero(np.tile(fold != k, VIEWS)).astype("int32")
        valid = np.flatnonzero(fold == k).astype("int32")
        tune.set_weights(initial)
        seed = SEED+10*k
        history = dict(head=train_head(pools, ids, labels, PLAN["head_epochs"],
                                      PLAN["head_batch"], seed, "head"))
        history["fine"] = train_tail(features, ids, labels, PLAN["fine_epochs"],
                                     PLAN["fine_batch"], seed+1, "fine")
        logits = predict_views(tune, features, valid, len(y))
        if not np.isfinite(logits).all():
            raise ValueError("Invalid predictions")
        model = folder / f"fold-{k}.weights.h5"
        scores = folder / f"fold-{k}.npz"
        full.save_weights(model)
        tune.set_weights(initial)
        full.load_weights(model)
        # Limit peak inference memory while all training features are still resident.
        checks = []
        for indices in np.array_split(valid[:24], 12 if size > 224 else 1):
            batch = tf.constant(raw[indices])
            checks.append((forward(batch) + forward(tf.reverse(batch, [2]))).numpy()/2)
        check = np.concatenate(checks)
        np.testing.assert_array_equal(check.argmax(1), logits[:len(check)].argmax(1))
        np.savez(scores, indices=valid, logits=logits)
        log = dict(fold=k, name=name, recipe=file_digest(lock), history=history,
                   correct=int(sum(logits.argmax(1) == y[valid])), count=len(valid),
                   files={p.name: file_digest(p) for p in [model, scores]}, verified=len(check))
        record.write_text(json.dumps(log, indent=2, allow_nan=False)+"\n")
        logs.append(log)
        print(name, "verified fold", k+1, log["correct"], len(valid), time.ctime(), flush=True)
    (OUT / f"{name}.json").write_text(json.dumps(logs, indent=2)+"\n")
    print(name, sum(log["correct"] for log in logs)/len(y), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=[*SIZES, "rad"])
    run(parser.parse_args().name)
