"""Two-stage transfer learning on the audited Kaggle partitions. Run via training/gpu.sh."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, recall_score

from backend.config import CLASS_NAMES, IMG_SIZE
from training.inputs import BACKBONES, DEFAULT_INPUTS, load_split, training_weights
from training.prepare import file_digest

keras = tf.keras
OUTPUT = Path("weights/transfer-v1")
CUT = {"efficientnet_b0": "block6a_project_bn", "densenet121": "pool4_pool",
       "efficientnet_v2_b0": "block6a_project_bn"}


def configure(seed):
    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("No TensorFlow GPU. Run with the WSL training/gpu.sh launcher.")
    tf.config.experimental.set_memory_growth(devices[0], True)
    keras.utils.set_random_seed(seed)
    keras.mixed_precision.set_global_policy("mixed_float16")
    print(tf.__version__, tf.config.experimental.get_device_details(devices[0]), flush=True)


def build(name):
    base = BACKBONES[name](include_top=False, pooling="avg", weights="imagenet",
                           input_shape=(IMG_SIZE, IMG_SIZE, 3))
    return split_backbone(base, name, CUT[name])


def split_backbone(base, name, cut_name):
    cut = base.get_layer(cut_name)
    prefix = keras.Model(base.input, cut.output, name="frozen_features")
    prefix.trainable = False
    tail = keras.Model(cut.output, base.output, name="late_features")
    for layer in tail.layers:
        layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)
    head = keras.Sequential([
        keras.layers.Input(shape=base.output_shape[1:]),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(len(CLASS_NAMES), dtype="float32", name="logits")
    ], name="classifier")
    # Explicit inference mode freezes BN statistics and stochastic depth, not gradients.
    features = keras.Input(shape=prefix.output_shape[1:], dtype="float16")
    tune = keras.Model(features, head(tail(features, training=False)), name="tune")
    image = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    full = keras.Model(image, head(base(image, training=False)), name=name + "_mri")
    return prefix, tail, head, tune, full


def batched(model, batch):
    spec = tf.TensorSpec([None, *model.input_shape[1:]], tf.float16)

    @tf.function(input_signature=[spec])
    def run(x):
        return model(x, training=False)

    def predict(x):
        return np.concatenate([run(x[i:i+batch]).numpy() for i in range(0, len(x), batch)])

    return predict


def extract(prefix, args):
    """Cache frozen activations in RAM, once for original slices and once per augmented view."""
    @tf.function(input_signature=[tf.TensorSpec((None, IMG_SIZE, IMG_SIZE, 3), tf.float32)])
    def forward(x):
        return prefix(x, training=False)

    def collect(split, view):
        print("Extracting", split, "view", view, flush=True)
        data = load_split(split, args.backbone, args.folder, args.batch_size,
                          augment=view > 0, seed=args.seed + 10 * view)
        xs, ys = [], []
        for i, (images, labels) in enumerate(data):
            values = forward(images)
            if i == 0 and "GPU:0" not in values.device:
                raise RuntimeError("Feature extraction was not placed on the GPU")
            xs.append(values.numpy())
            ys.append(labels.numpy())
            if (i+1) % 50 == 0:
                print("  batches", i+1, "/", len(data), flush=True)
        return np.concatenate(xs), np.concatenate(ys)

    valid, vy = collect("validation", 0)
    views = [collect("train", i) for i in range(args.views+1)]
    return np.concatenate([a for a, _ in views]), np.concatenate([b for _, b in views]), valid, vy


def score(y, logits):
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    pred = logits.argmax(1)
    return dict(macro_f1=float(f1_score(y, pred, average="macro")),
                accuracy=float(np.mean(pred == y)),
                glioma_recall=float(recall_score(y, pred, labels=[CLASS_NAMES.index("glioma")],
                                                 average=None, zero_division=0)[0]))


def rank(row):
    return row.get("selection_f1", row["macro_f1"]), row["glioma_recall"], row["accuracy"]


def fit_stage(model, stage, x, y, valid, vy, batch, epochs, lr, weights, history, args, run,
              *, sample_weights=None, stress=None):
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4, clipnorm=1.),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"], jit_compile=False, steps_per_execution=8)
    predict = batched(model, batch)
    factors = weights[y] if sample_weights is None else sample_weights
    data = tf.data.Dataset.from_tensor_slices((x, y, factors))
    data = data.shuffle(len(y) if stress is not None else min(len(y), 1024),
                        seed=args.seed).batch(batch).prefetch(1)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    data = data.with_options(options)
    best, state, stale = None, None, 0
    for epoch in range(1, epochs+1):
        start = time.monotonic()
        fit = model.fit(data, epochs=1, verbose=0, shuffle=False)
        row = dict(stage=stage, epoch=epoch, loss=float(fit.history["loss"][0]),
                   train_accuracy=float(fit.history["accuracy"][0]), **score(vy, predict(valid)))
        if stress is not None:
            row["stress_f1"] = score(vy, predict(stress))["macro_f1"]
            row["selection_f1"] = (row["macro_f1"] + row["stress_f1"]) / 2
        if not np.isfinite(row["loss"]):
            raise RuntimeError("Nonfinite loss")
        row["seconds"] = round(time.monotonic() - start, 2)
        history.append(row)
        print(json.dumps(row), flush=True)
        (run / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if best is None or rank(row) > rank(best):
            best, state, stale = row, model.get_weights(), 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.set_weights(state)
    return best


def train(args):
    name = args.backbone
    run = args.output / name
    if (run / "validation.json").exists():
        raise FileExistsError(f"Completed run exists at {run}. Choose another --output.")
    run.mkdir(parents=True, exist_ok=True)
    configure(args.seed)
    print("Training", name, "on", args.folder, flush=True)
    prefix, tail, head, tune, full = build(name)
    print("Frozen through", CUT[name], "cache shape", prefix.output_shape, flush=True)
    x, y, valid, vy = extract(prefix, args)
    counts = json.loads((args.folder / "summary.json").read_text())["counts"]
    if not np.array_equal(np.bincount(y), [(args.views+1)*counts["train"][k] for k in CLASS_NAMES]):
        raise ValueError("Unexpected training counts")
    weights = np.array(list(training_weights(args.folder).values()), dtype="float32")
    pool = batched(tail, args.batch_size)
    history = []
    print("Learning four-class head", flush=True)
    head_best = fit_stage(head, "head", pool(x), y, pool(valid), vy, 64, args.head_epochs,
                          .003, weights, history, args, run)
    full.save_weights(run / "head.weights.h5")
    print("Fine-tuning convolutional layers", flush=True)
    fine_best = fit_stage(tune, "fine", x, y, valid, vy, args.batch_size,
                          args.fine_epochs, 5e-5, weights, history, args, run)
    best = max([head_best, fine_best], key=rank)
    if best is head_best:
        full.load_weights(run / "head.weights.h5")
    path = run / "best.keras"
    full.save(path)
    # Validate the serialized full network, including the prefix bypassed during fitting.
    restored = keras.models.load_model(path, compile=False)
    predictions, labels = infer(restored, "validation", name, args.folder, args.batch_size)
    checked = score(labels, predictions)
    if abs(checked["macro_f1"] - best["macro_f1"]) > .01:
        raise RuntimeError(f"Checkpoint verification differs: {best} vs {checked}")
    report = dict(backbone=name, classes=CLASS_NAMES, source=str(args.folder),
                  manifest=file_digest(args.folder / "manifest.csv"), seed=args.seed,
                  imagenet=True, frozen_through=CUT[name], augmented_views=args.views,
                  batch=args.batch_size, class_weights=weights.tolist(), best=best,
                  validation=checked, checkpoint_sha256=file_digest(path))
    (run / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Verified saved model", name, checked, flush=True)


def infer(model, split, name, folder, batch):
    @tf.function(input_signature=[tf.TensorSpec((None, IMG_SIZE, IMG_SIZE, 3), tf.float32)])
    def predict(images):
        return model(images, training=False)

    scores, labels = [], []
    for x, y in load_split(split, name, folder, batch_size=batch):
        scores.append(predict(x).numpy())
        labels.append(y.numpy())
    return np.concatenate(scores), np.concatenate(labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=BACKBONES)
    parser.add_argument("--folder", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--views", type=int, default=1)
    parser.add_argument("--head-epochs", type=int, default=12)
    parser.add_argument("--fine-epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    train(parser.parse_args())
