"""Phase 3 input pipeline. No implicit test access or offline augmentation."""
import json
from pathlib import Path

import tensorflow as tf

from backend.config import CLASS_NAMES, IMG_SIZE
from training.kaggle_v2 import PREPARED as DEFAULT_INPUTS
from training.prepare import RECORD_BYTES, SPLITS, file_digest

BACKBONES = {
    "efficientnet_b0": tf.keras.applications.EfficientNetB0,
    "densenet121": tf.keras.applications.DenseNet121,
    "efficientnet_v2_b0": tf.keras.applications.EfficientNetV2B0,
}


def training_weights(folder=DEFAULT_INPUTS):
    """Optional inverse-frequency weights calculated from the fit split alone."""
    counts = json.loads((Path(folder) / "summary.json").read_text())["counts"]["train"]
    return {i: sum(counts.values()) / (len(counts) * counts[name])
            for i, name in enumerate(CLASS_NAMES)}


def preprocess(images, backbone):
    """Transform padded RGB values (0–255) for both training and local prediction."""
    if backbone not in BACKBONES:
        raise ValueError("Unknown backbone")
    images = tf.cast(images, tf.float32)
    if backbone == "densenet121":
        return tf.keras.applications.densenet.preprocess_input(images)
    # Both EfficientNet variants include rescaling in the model itself.
    return images


def load_split(split, backbone, folder=DEFAULT_INPUTS, batch_size=8, augment=False, seed=42):
    """Return (float32 images, integer labels) batches with model-specific preprocessing."""
    if split not in SPLITS or backbone not in BACKBONES:
        raise ValueError("Unknown split or backbone")
    if augment and split != "train":
        raise ValueError("Augmentation is only permitted for training")
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text())
    path = folder / f"{split}.bin"
    count = summary["totals"][split]
    if (summary["classes"] != CLASS_NAMES or summary["size"] != IMG_SIZE or
            path.stat().st_size != count * RECORD_BYTES or
            file_digest(path) != summary["checksums"][path.name]):
        raise ValueError(f"Invalid {split} data. Run training.prepare --verify.")
    data = tf.data.FixedLengthRecordDataset(str(path), RECORD_BYTES, buffer_size=4 * 1024**2)
    data = data.apply(tf.data.experimental.assert_cardinality(count))
    if split == "train":
        data = data.shuffle(min(count, 512), seed=seed, reshuffle_each_iteration=True)
    if augment:
        transforms = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(.025, fill_mode="constant", seed=seed+1),
            tf.keras.layers.RandomZoom(.05, fill_mode="constant", seed=seed+2),
        ])

    def parse(records):
        raw = tf.io.decode_raw(records, tf.uint8, fixed_length=RECORD_BYTES)
        labels = tf.cast(raw[:, 0], tf.int32)
        images = tf.reshape(raw[:, 1:], [-1, IMG_SIZE, IMG_SIZE, 3])
        if augment:
            images = transforms(tf.cast(images, tf.float32), training=True)
        return preprocess(images, backbone), labels

    return data.batch(batch_size).map(parse, num_parallel_calls=1).prefetch(1)
