"""GPU feature extraction for the high-resolution EfficientNetV2-B0 experiment."""
import json

import numpy as np
import tensorflow as tf

from training.finetune import configure, split_backbone
from training.phase5_data import SEED, VIEWS, dataset
from training.phase6_data import ROOT, SIZE, images
from training.prepare import file_digest
from training.robust import transform

CUT = "block6f_add"


def network():
    base = tf.keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", pooling="avg", input_shape=(SIZE, SIZE, 3))
    return split_backbone(base, "phase6_effnet", CUT)


def extract():
    info, y, _, _, _ = dataset()
    verify = ROOT / "ready.json"
    if verify.exists():
        raise FileExistsError("Features already cached")
    configure(SEED)
    prefix, tail, _, _, _ = network()
    print("Frozen through", CUT, prefix.output_shape, flush=True)
    raw = images(info, len(y))

    @tf.function(input_signature=[tf.TensorSpec([None, SIZE, SIZE, 1], tf.uint8),
                                  tf.TensorSpec([2], tf.int32)])
    def forward(x, key):
        x = tf.cast(x, tf.float32) / 255.
        x = tf.case([(key[0] == 0, lambda: x), (key[0] == 1, lambda: tf.reverse(x, [2]))],
                    default=lambda: transform(x, key + [SEED, 0], SIZE))
        h = prefix(tf.image.grayscale_to_rgb(x * 255.), training=False)
        return h, tail(h, training=False)

    checks = {}
    for view in range(VIEWS):
        blocks, pools = [], []
        for i in range(0, len(y), 24):
            h, p = forward(raw[i:i+24], tf.constant([view, i]))
            if "GPU:0" not in h.device or "GPU:0" not in p.device:
                raise RuntimeError("Expected GPU features")
            blocks.append(h.numpy())
            pools.append(p.numpy())
            if i % 960 == 0:
                print("View", view+1, "row", i, flush=True)
        for key, items in [("block", blocks), ("pool", pools)]:
            path = ROOT / f"{key}{view}.npy"
            values = np.concatenate(items)
            if not np.isfinite(values).all():
                raise ValueError("Invalid features")
            np.save(path, values)
            checks[path.name] = file_digest(path)
    ready = dict(manifest=info["manifest"], files=checks, cut=CUT,
                 inputs=file_digest(ROOT / "inputs.json"))
    verify.write_text(json.dumps(ready, indent=2) + "\n")
    print("Cached", len(y)*VIEWS, "views", flush=True)


if __name__ == "__main__":
    extract()
