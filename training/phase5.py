"""Train the fixed Phase 5 recipe across the five development folds."""
import json
import time

import numpy as np
import tensorflow as tf

from training.finetune import build, configure
from training.grouped_pilot import FOLDS
from training.phase5_data import CACHE, RESULTS, SEED, VIEWS, WEIGHTS, dataset
from training.prepare import file_digest

keras = tf.keras
RECIPE = dict(seed=SEED, views=VIEWS, head_epochs=10, fine_epochs=6, binary_epochs=14,
              fine_batch=48, head_lr=.003, fine_lr=.00007, binary_lr=.001,
              specialist_weight=.4, schedule="fixed", frozen_through="pool4_pool")


def load_features(info, n):
    ready = json.loads((CACHE / "ready.json").read_text())
    if ready["manifest"] != info["manifest"]:
        raise ValueError("Stale feature manifest")

    def read(key):
        path = CACHE / key
        if ready["files"][key] != file_digest(path):
            raise ValueError(f"Changed cache file {path}")
        x = np.load(path)
        if len(x) != n:
            raise ValueError("Missing rows")
        return x

    with tf.device("/GPU:0"):
        blocks = tf.constant(np.concatenate([read(f"block{i}.npy") for i in range(VIEWS)]))
        pooled = tf.constant(np.concatenate([read(f"pool{i}.npy") for i in range(VIEWS)]))
        # Specialist sees multiple scales, including the spatial variation of early features.
        pieces = []
        for x in tf.split(blocks, VIEWS):
            mean, var = tf.nn.moments(tf.cast(x, tf.float32), axes=[1, 2])
            pieces.append(tf.concat([mean, tf.sqrt(var)], axis=1))
        both = tf.concat([tf.concat(pieces, axis=0), tf.cast(pooled, tf.float32)], axis=1)
        binary = tf.cast(tf.math.l2_normalize(tf.sqrt(tf.nn.relu(both)), 1) * 32., tf.float16)
    return blocks, pooled, binary


def trainer(model, rate):
    opt = keras.mixed_precision.LossScaleOptimizer(
        keras.optimizers.AdamW(rate, weight_decay=1e-4, clipnorm=1.), initial_scale=1024.)
    variables = model.trainable_variables
    opt.build(variables)
    initial = [v.numpy().copy() for v in opt.variables]

    @tf.function(reduce_retracing=True)
    def step(x, y, weights):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = tf.reduce_mean(weights * tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=y, logits=logits))
            scaled = opt.scale_loss(loss)
        grads = tape.gradient(scaled, variables)
        opt.apply_gradients(zip(grads, variables))
        return loss

    def fit(features, ids, labels, epochs, batch, seed, name):
        for var, value in zip(opt.variables, initial, strict=True):
            var.assign(value)
        weights = np.bincount(labels[ids]).astype("float32") ** -.5
        weights /= weights[labels[ids]].mean()
        y = tf.constant(labels)
        w = tf.constant(weights[labels[ids]])
        train_idx = tf.constant(ids, tf.int32)
        rng = np.random.default_rng(seed)
        history = []
        for epoch in range(epochs):
            start = time.monotonic()
            order = rng.permutation(len(ids)).astype("int32")
            losses = []
            for pos in range(0, len(order), batch):
                select = order[pos:pos+batch]
                idx = tf.gather(train_idx, select)
                loss = step(tf.gather(features, idx), tf.gather(y, idx), tf.gather(w, select))
                losses.append(loss)
            value = float(tf.reduce_mean(tf.stack(losses)))
            if not np.isfinite(value) or "GPU:0" not in loss.device:
                raise RuntimeError(f"Training failed on {loss.device}, loss={value}")
            history.append(value)
            if name == "fine" or epoch == epochs - 1:
                print(name, epoch + 1, "loss", round(value, 5), "seconds",
                      round(time.monotonic() - start, 1), flush=True)
        if int(opt.iterations.numpy()) == 0:
            raise RuntimeError("No optimizer updates")
        return history

    return fit


def predict_views(model, x, valid, n):
    def score(ids):
        return np.concatenate([model(tf.gather(x, batch), training=False).numpy()
                               for batch in np.array_split(ids, (len(ids) + 47) // 48)])
    return (score(valid) + score(valid + n)) / 2.


def main():
    info, target, fold, _, _ = dataset()
    configure(SEED)
    RESULTS.mkdir(exist_ok=True, parents=True)
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    plan = dict(**RECIPE, manifest=info["manifest"])
    lock = RESULTS / "recipe.json"
    if lock.exists() and json.loads(lock.read_text()) != plan:
        raise ValueError("Recipe changed")
    lock.write_text(json.dumps(plan, indent=2) + "\n")
    _, _, head, tune, full = build("densenet121")
    specialist = keras.Sequential([
        keras.Input((2048,), dtype="float16"), keras.layers.Dropout(.25),
        keras.layers.Dense(256, activation="gelu"), keras.layers.Dropout(.4),
        keras.layers.Dense(2, dtype="float32")], name="glioma_meningioma")
    init_tune = tune.get_weights()
    init_binary = specialist.get_weights()
    n = len(target)
    labels = np.tile(target, VIEWS)
    blocks, pooled, binary = load_features(info, n)
    fit_head = trainer(head, RECIPE["head_lr"])
    fit_tune = trainer(tune, RECIPE["fine_lr"])
    fit_binary = trainer(specialist, RECIPE["binary_lr"])
    for k in range(FOLDS):
        out = WEIGHTS / f"fold-{k}"
        out.mkdir(exist_ok=True)
        done = RESULTS / f"fold-{k}.json"
        if done.exists():
            print("Already completed", k)
            continue
        ids = np.flatnonzero(np.tile(fold != k, VIEWS)).astype("int32")
        pair = ids[labels[ids] < 2]
        valid = np.flatnonzero(fold == k).astype("int32")
        print("Fold", k+1, "training", len(ids)//VIEWS, "specialist", len(pair)//VIEWS,
              "validation", len(valid), flush=True)
        # Reset every trainable layer and frozen statistic, including the shared head.
        tune.set_weights(init_tune)
        specialist.set_weights(init_binary)
        seed = SEED + k * 10
        hist = dict(head=fit_head(pooled, ids, labels, RECIPE["head_epochs"], 128, seed, "head"))
        hist["fine"] = fit_tune(blocks, ids, labels, RECIPE["fine_epochs"],
                                RECIPE["fine_batch"], seed+1, "fine")
        hist["binary"] = fit_binary(binary, pair, labels, RECIPE["binary_epochs"],
                                    64, seed+2, "binary")
        full.save(out / "main.keras")
        specialist.save(out / "pair.keras")
        primary = predict_views(tune, blocks, valid, n)
        two = predict_views(specialist, binary, valid, n)
        if not np.isfinite(primary).all() or not np.isfinite(two).all():
            raise ValueError("Nonfinite scores")
        np.savez(out / "scores.npz", indices=valid, primary=primary, binary=two)
        files = {name: file_digest(out / name) for name in ("main.keras", "pair.keras", "scores.npz")}
        accuracy = float(np.mean(primary.argmax(1) == target[valid]))
        record = dict(fold=k, count=len(valid), train=len(ids)//VIEWS, pair_train=len(pair)//VIEWS,
                      accuracy=accuracy, history=hist, files=files)
        done.write_text(json.dumps(record, indent=2) + "\n")
        print("Saved fold", k+1, "primary accuracy", accuracy, flush=True)


if __name__ == "__main__":
    main()
