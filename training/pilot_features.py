"""Extract fixed ImageNet features. Never use a checkpoint trained on prior MRI splits."""
import json

import numpy as np
import tensorflow as tf

from backend.config import IMG_SIZE
from training.finetune import configure
from training.grouped_pilot import PILOT, RESULTS
from training.prepare import file_digest
from training.robust import inputs, normalize


def extract():
    info = json.loads((RESULTS / "groups.json").read_text())
    path = PILOT / "development.bin"
    if file_digest(path) != info["data"] or file_digest(PILOT / "development.json") != info["manifest"]:
        raise ValueError("Changed pilot data")
    configure(42)
    base = tf.keras.applications.DenseNet121(include_top=False, weights="imagenet",
                                              input_shape=(IMG_SIZE, IMG_SIZE, 3))
    pool = tf.keras.layers.GlobalAveragePooling2D(dtype="float32")
    net = tf.keras.Model(base.input, [pool(base.get_layer("pool4_relu").output), pool(base.output)])

    @tf.function(input_signature=[tf.TensorSpec((None, IMG_SIZE, IMG_SIZE, 3), tf.uint8)])
    def forward(rgb):
        x = inputs(normalize(rgb))
        both = tf.concat([x, tf.reverse(x, [2])], axis=0)
        blocks = []
        for block in net(both, training=False):
            a, b = tf.split(block, 2, axis=0)
            blocks.append(tf.math.l2_normalize(tf.sqrt(tf.maximum((a+b)/2., 0.)), axis=1))
        return tf.concat(blocks, axis=1) / tf.sqrt(2.)

    count = info["kaggle_development"] + sum(info["external_train"].values())
    data = tf.data.FixedLengthRecordDataset(str(path), IMG_SIZE * IMG_SIZE * 3)
    data = data.apply(tf.data.experimental.assert_cardinality(count))
    features = []
    for i, raw in enumerate(data.batch(12).prefetch(2)):
        rgb = tf.reshape(tf.io.decode_raw(raw, tf.uint8), [-1, IMG_SIZE, IMG_SIZE, 3])
        x = forward(rgb)
        if "GPU:0" not in x.device:
            raise RuntimeError("Expected GPU features")
        features.append(x.numpy())
        if i % 50 == 0:
            print("Processing", i * 12, "/", count, flush=True)
    x = np.concatenate(features)
    if len(x) != count or not np.isfinite(x).all():
        raise ValueError("Incomplete feature matrix")
    np.savez(PILOT / "features.npz", x=x, manifest=info["manifest"])
    print("Extracted", x.shape, flush=True)


if __name__ == "__main__":
    extract()
