"""GPU training with auxiliary mask supervision and image-only attention at inference."""
import argparse
import json
import time

import numpy as np
import tensorflow as tf

from training.finetune import configure
from training.phase5_data import dataset
from training.prepare import file_digest
from training.region_plan import (BACKBONES, CONTROL, SPLITS, cache_for, partition, recipe, split_id,
                                  targets)
from training.region_sources import OUT, WEIGHTS

keras = tf.keras


def load_features(name, info, n):
    folder = cache_for(name)
    ready = json.loads((folder / "ready.json").read_text())
    if ready["manifest"] != info["manifest"] or ready.get("backbone", "densenet121") != name:
        raise ValueError("Unexpected ImageNet cache")

    def load(kind):
        items = []
        for view in [0, 1]:
            path = folder / f"{kind}{view}.npy"
            if file_digest(path) != ready["files"][path.name]:
                raise ValueError(f"Changed features: {path}")
            x = np.load(path, mmap_mode="r")
            if len(x) != n or x.dtype != np.float16:
                raise ValueError("Changed feature dimensions")
            items.append(x)
        with tf.device("/GPU:0"):
            return tf.constant(np.concatenate(items))

    x, p = load("block"), load("pool")
    if tuple(x.shape[1:3]) != (7, 7) or "GPU:0" not in x.device:
        raise ValueError("Expected 7x7 features on GPU")
    return tf.reshape(x, (2*n, 49, -1)), p


def network(channels, pooled, plan):
    # No auxiliary target or ground truth mask is an input to this model.
    layer = keras.layers
    x = keras.Input((plan.get("grid", 7)**2, channels), dtype="float16")
    p = keras.Input((pooled,), dtype="float16")
    z = layer.LayerNormalization(center=False, scale=False)(x)
    z = layer.Dropout(.15, noise_shape=(None, 1, channels))(z)
    z = layer.Dense(plan["hidden"], activation="gelu")(z)
    z = layer.LayerNormalization()(z)
    logits = layer.Dense(1, use_bias=False)(z)
    attention = layer.Softmax(name="attention")(layer.Flatten()(logits))
    local = layer.Dot(axes=(1, 1))([attention, z])
    global_features = layer.LayerNormalization(center=False, scale=False)(p)
    global_features = layer.Dropout(.4)(global_features)
    global_features = layer.Dense(plan["hidden"], activation="gelu")(global_features)
    global_features = layer.LayerNormalization()(global_features)
    joined = layer.Concatenate()([local, global_features, attention])
    scores = layer.Dense(4, name="classes")(layer.Dropout(.35)(joined))
    return keras.Model([x, p], [scores, attention])


def make_trainer(x, p, y, masks, plan, *, head=None, tail=None):
    grid = plan.get("grid", 7)
    model = head if head is not None else network(int(x.shape[-1]), int(p.shape[-1]), plan)
    trainable = list(model.trainable_variables)
    if tail is not None:
        trainable.extend(tail.trainable_variables)
    optimizer = keras.optimizers.AdamW(plan["lr"], weight_decay=.0001, clipnorm=1.,
                                       loss_scale_factor=128. if tail is not None else None)
    optimizer.build(trainable)
    # The second stage starts from the current fold's fitted head and the original tail.
    reset = model.variables if tail is None else tail.variables
    variables = [*reset, *optimizer.variables]
    initial = [v.numpy().copy() for v in variables]
    n = len(y)
    with tf.device("/GPU:0"):
        labels = tf.constant(np.tile(y, 2), dtype=tf.int32)
        areas = np.concatenate([masks, masks[:, :, ::-1]]).reshape(2*n, grid*grid)
        distribution = tf.constant(areas / np.maximum(areas.sum(1, keepdims=True), 1e-8))

    def forward(idx, training):
        spatial = tf.gather(x, idx)
        if tail is None:
            pooled = tf.gather(p, idx)
        else:
            block = tf.reshape(spatial, [-1, grid, grid, x.shape[-1]])
            pooled = tail(block, training=False)
        return model([spatial, pooled], training=training)

    @tf.function(input_signature=[tf.TensorSpec([None], tf.int32), tf.TensorSpec([4], tf.float32)])
    def step(idx, weights):
        true = tf.gather(labels, idx)
        target = tf.gather(distribution, idx)
        with tf.GradientTape() as tape:
            scores, att = forward(idx, True)
            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=true, logits=scores)
            cls = tf.reduce_mean(ce * tf.gather(weights, true))
            # All-zero targets contribute no localization gradient.
            roi = -tf.reduce_sum(target * tf.math.log(tf.maximum(att, 1e-7)))
            roi /= tf.maximum(tf.reduce_sum(target), 1.)
            loss = cls + plan["mask_weight"] * roi
            scaled = optimizer.scale_loss(loss)
        grads = tape.gradient(scaled, trainable)
        optimizer.apply_gradients(zip(grads, trainable))
        return tf.stack([cls, roi])

    @tf.function(input_signature=[tf.TensorSpec([None], tf.int32)])
    def predict(idx):
        scores, attention = forward(idx, False)
        other, mirrored = forward(idx+n, False)
        a = tf.reshape(attention, [-1, grid, grid])
        b = tf.reverse(tf.reshape(mirrored, [-1, grid, grid]), [2])
        return (scores+other)/2, (a+b)/2

    def fit(train, valid, path):
        for variable, value in zip(variables, initial, strict=True):
            variable.assign(value)
        rng = np.random.default_rng(plan["seed"])
        ids = np.concatenate([train, train+n]).astype("int32")
        weights = np.bincount(y[train], minlength=4).astype("float32")**plan["class_weight_power"]
        weights /= weights[y[train]].mean()
        history = []
        for epoch in range(plan["epochs"]):
            rng.shuffle(ids)
            optimizer.learning_rate.assign(plan["lr"] * (.1 + .9 * np.cos(
                np.pi * epoch / (2*plan["epochs"]))**2))
            losses = [step(ids[i:i+plan["batch"]], weights)
                      for i in range(0, len(ids), plan["batch"])]
            if "GPU:0" not in losses[0].device:
                raise RuntimeError("GPU required for gradient updates")
            history.append(tf.reduce_mean(losses, axis=0).numpy().tolist())
        if not np.isfinite(history).all() or int(optimizer.iterations.numpy()) == 0:
            raise ValueError("Training failed")
        ids = valid.astype("int32")
        batch = plan["batch"] if tail is not None else 128
        batches = [predict(ids[i:i+batch]) for i in range(0, len(ids), batch)]
        logits, attention = [np.concatenate([t.numpy() for t in seq]) for seq in zip(*batches)]
        if not np.isfinite(logits).all():
            raise ValueError("Invalid predictions")
        np.testing.assert_allclose(attention.sum((1, 2)), 1., atol=1e-5)
        if path is not None:
            model.save_weights(path)
            before = predict(ids[:24])
            for v in model.trainable_variables:
                v.assign(tf.zeros_like(v))
            model.load_weights(path)
            for a, b in zip(before, predict(ids[:24])):
                np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-5)
        return logits, attention, history

    return fit


def train(name):
    info, y, fold, groups, _ = dataset()
    meta, masks, _ = targets(info, len(y))
    plan = recipe(info, meta)
    folder = WEIGHTS / name
    folder.mkdir(parents=True, exist_ok=True)
    control = name == CONTROL
    if control:
        masks = np.zeros_like(masks)
        plan.update(mask_weight=0., members=[BACKBONES[0]], primary=CONTROL, inner=None)
    lock = OUT / ("control_recipe.json" if control else "recipe.json")
    if lock.exists() and json.loads(lock.read_text()) != plan:
        raise ValueError("Incompatible saved recipe")
    lock.write_text(json.dumps(plan, indent=2)+"\n")
    configure(plan["seed"])
    keras.mixed_precision.set_global_policy("float32")
    print("Reading features", name, flush=True)
    x, p = load_features(BACKBONES[0] if control else name, info, len(y))
    fit = make_trainer(x, p, y, masks, plan)
    logs = []
    for held in SPLITS:
        if control and len(held) != 1:
            continue
        start = time.monotonic()
        suffix = split_id(held)
        train_ids, valid = partition(fold, groups, held)
        record = folder / f"{suffix}.json"
        if record.exists():
            item = json.loads(record.read_text())
            if item["recipe"] != file_digest(lock):
                raise ValueError("Run mismatch")
            for key, sha in item["files"].items():
                if file_digest(folder / key) != sha:
                    raise ValueError("File mismatch")
            logs.append(item)
            continue
        weights = folder / f"{suffix}.weights.h5" if len(held) == 1 else None
        scores = folder / f"{suffix}.npz"
        logits, attention, history = fit(train_ids, valid, weights)
        np.savez(scores, ids=valid, logits=logits, attention=attention)
        files = {scores.name: file_digest(scores)}
        if weights:
            files[weights.name] = file_digest(weights)
        item = dict(name=name, excluded=list(held), recipe=file_digest(lock),
                    trained=len(train_ids), supervised=int(sum(masks[train_ids].sum((1, 2)) > 0)),
                    verified=24 if weights else 0, files=files, final_losses=history[-1],
                    correct=int(sum(logits.argmax(1) == y[valid])), count=len(valid))
        record.write_text(json.dumps(item, indent=2)+"\n")
        logs.append(item)
        print(name, suffix, item["correct"], "/", len(valid), round(time.monotonic()-start, 1),
              "seconds", flush=True)
    (OUT / f"{name}.json").write_text(json.dumps(logs, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=(*BACKBONES, CONTROL))
    train(parser.parse_args().backbone)
