"""DenseNet v2. Train only on the v1 fit rows, with image-style variation."""
import json
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from backend.config import CLASS_NAMES, IMG_SIZE
from training.finetune import CUT, batched, build, configure, fit_stage, rank, score
from training.inputs import preprocess
from training.prepare import RECORD_BYTES, file_digest, verify
from training.shift import OUTPUT, PREPARED, RESULTS, records

NAME = "densenet121"
RUN = OUTPUT / NAME
SEED = 42
BATCH = 16
VIEWS = 4


def normalize(rgb):
    """Standardize grayscale intensity with each image's own approximate 99.5th percentile."""
    gray = tf.image.rgb_to_grayscale(tf.cast(rgb, tf.float32))
    samples = tf.reshape(gray[:, ::2, ::2], [tf.shape(gray)[0], -1])
    high = tf.math.top_k(samples, k=63).values[:, -1, None, None, None]
    return tf.clip_by_value(gray / tf.maximum(high, 1.), 0., 1.)


def transform(gray, seed, size=IMG_SIZE):
    """Seeded simulated acquisition changes. Geometry is shared across channels."""
    n = tf.shape(gray)[0]
    draws = tf.random.stateless_uniform([10, n], seed)
    a = (draws[0] - .5) * .40
    scale = .87 + .28 * draws[1]
    c, s = tf.cos(a) * scale, tf.sin(a) * scale
    mid = (size - 1) / 2.
    dx = mid * (1. - c + s) + (draws[2] - .5) * 14.
    dy = mid * (1. - c - s) + (draws[3] - .5) * 14.
    z = tf.zeros_like(c)
    matrix = tf.stack([c, -s, dx, s, c, dy, z, z], axis=1)
    x = tf.raw_ops.ImageProjectiveTransformV3(
        images=gray, transforms=matrix, output_shape=[size, size],
        interpolation="BILINEAR", fill_mode="CONSTANT", fill_value=0.)
    flip, gamma, gain, blur, noise, offset = [d[:, None, None, None] for d in tf.unstack(draws[4:])]
    x = tf.where(flip < .5, tf.reverse(x, [2]), x)
    x = tf.pow(tf.maximum(x, 0.), .62 + gamma * .92) * (.76 + .43 * gain)
    low = tf.image.resize(tf.image.resize(x, [size//2, size//2]), [size, size])
    x = x + blur ** 2 * (low - x)
    x += tf.random.stateless_normal(tf.shape(x), seed + [0, 1000]) * (.027 * noise)
    return tf.clip_by_value(x + (offset - .5) * .045, 0., 1.)


def inputs(gray):
    return preprocess(tf.image.grayscale_to_rgb(255. * gray), NAME)


def batches(split):
    y, _ = records(split)
    data = np.memmap(PREPARED / f"{split}.bin", dtype=np.uint8, mode="r",
                     shape=(len(y), RECORD_BYTES))
    np.testing.assert_array_equal(y, data[:, 0])
    for start in range(0, len(y), BATCH):
        yield data[start:start + BATCH, 1:].reshape(-1, IMG_SIZE, IMG_SIZE, 3)


def factors(y, standard):
    # Soften inverse-frequency weighting. Boost underrepresented formats within
    # a class by at most 3x and preserve total weight per class.
    w = np.ones(len(y), dtype=np.float32)
    for i in range(len(CLASS_NAMES)):
        mask = y == i
        for flag in (True, False):
            group = mask & (standard == flag)
            if group.any():
                w[group] = min(3., np.sqrt(mask.sum() / group.sum()))
        w[mask] /= w[mask].mean() * np.sqrt(mask.sum())
    return w / w.mean()


def extract(prefix):
    @tf.function(input_signature=[tf.TensorSpec((None, IMG_SIZE, IMG_SIZE, 3), tf.uint8),
                                  tf.TensorSpec((2,), tf.int32)])
    def forward(rgb, key):
        x = normalize(rgb)
        gray = tf.cond(key[0] > 0, lambda: transform(x, key), lambda: x)
        return prefix(inputs(gray), training=False)

    def collect(split, view):
        print("Extracting", split, view, flush=True)
        cache = []
        for i, batch in enumerate(batches(split)):
            out = forward(batch, tf.constant([SEED + view if view else 0, i]))
            if i == 0 and "GPU:0" not in out.device:
                raise RuntimeError("Expected GPU placement")
            cache.append(out.numpy())
        return np.concatenate(cache)

    valid = collect("validation", 0)
    stress = collect("validation", 100)
    train = np.concatenate([collect("train", v) for v in range(VIEWS)])
    return train, valid, stress


def predict_logits(model, rgb, flip=True):
    x = inputs(normalize(rgb))
    z = model(x, training=False)
    if flip:
        z = (z + model(tf.reverse(x, [2]), training=False)) / 2
    return z


def infer(model, split, flip=True):
    @tf.function(input_signature=[tf.TensorSpec((None, IMG_SIZE, IMG_SIZE, 3), tf.uint8)])
    def run(rgb):
        return predict_logits(model, rgb, flip)

    logits = np.concatenate([run(batch).numpy() for batch in batches(split)])
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    return logits.astype("float64")


def train():
    if (RESULTS / "selection.json").exists() or (RUN / "best.keras").exists():
        raise FileExistsError("A v2 checkpoint already exists.")
    verify(PREPARED)
    configure(SEED)
    RUN.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True, parents=True)
    prefix, tail, head, tune, full = build(NAME)
    x, valid, stress = extract(prefix)
    y, standard = records("train")
    vy, _ = records("validation")
    w = np.tile(factors(y, standard), VIEWS)
    labels = np.tile(y, VIEWS)
    assert len(x) == len(w) == len(labels)
    pool = batched(tail, BATCH)
    args = SimpleNamespace(seed=SEED, patience=4)
    history = []
    print("Training head", flush=True)
    first = fit_stage(head, "head", pool(x), labels, pool(valid), vy, 64, 12, .003,
                      None, history, args, RUN, sample_weights=w, stress=pool(stress))
    full.save_weights(RUN / "head.weights.h5")
    print("Fine-tuning", flush=True)
    second = fit_stage(tune, "fine", x, labels, valid, vy, BATCH, 10, 4e-5,
                       None, history, args, RUN, sample_weights=w, stress=stress)
    best = max([first, second], key=rank)
    if best is first:
        full.load_weights(RUN / "head.weights.h5")
    path = RUN / "best.keras"
    full.save(path)
    restored = tf.keras.models.load_model(path, compile=False)
    checked = score(vy, infer(restored, "validation", flip=False))
    if abs(checked["macro_f1"] - best["macro_f1"]) > .01:
        raise ValueError("Serialized checkpoint did not reproduce validation")
    valid_scores = score(vy, infer(restored, "validation"))
    info = dict(backbone=NAME, classes=CLASS_NAMES, seed=SEED, frozen_through=CUT[NAME],
                batch=BATCH, views=VIEWS, best=best, validation_single=checked,
                validation=valid_scores, checkpoint_sha256=file_digest(path),
                manifest=file_digest(PREPARED / "manifest.csv"),
                preprocessing="grayscale_p995_densenet", inference="mean_logits_horizontal_flip")
    (RESULTS / "history.json").write_bytes((RUN / "history.json").read_bytes())
    with (RESULTS / "selection.json").open("x") as f:
        json.dump(info, f, indent=2)
    print("Locked v2", info, flush=True)


if __name__ == "__main__":
    train()
