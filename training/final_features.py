"""Cache frozen ImageNet feature grids for the two-view 320 px experiment."""
import argparse
import json
import time

import numpy as np
import tensorflow as tf

from training.ensemble_models import depthwise_model
from training.final_data import GRID, ROOT, SIZE, images
from training.finetune import configure
from training.phase5_data import SEED, dataset
from training.phase7_data import OUT as PHASE7
from training.prepare import file_digest
from training.region_plan import BACKBONES

keras = tf.keras
DENSE, EFF, CONV = BACKBONES
CUTS = {DENSE: "pool4_pool", EFF: "block6a_project_bn", CONV: "convnext_tiny_downsampling_block_2"}


def inputs(x, name):
    rgb = tf.image.grayscale_to_rgb(tf.cast(x, tf.float32))
    return keras.applications.densenet.preprocess_input(rgb) if name == DENSE else rgb


def backbone(name):
    kwargs = dict(weights="imagenet", pooling="avg", include_top=False, input_shape=(SIZE, SIZE, 3))
    if name == DENSE:
        base = keras.applications.DenseNet121(**kwargs)
    elif name == EFF:
        base = keras.applications.EfficientNetV2B0(**kwargs)
    elif name == CONV:
        base = depthwise_model(keras.applications.ConvNeXtTiny(**kwargs))
    else:
        raise ValueError(name)
    cut = base.get_layer(CUTS[name]).output
    prefix = keras.Model(base.input, cut, name="prefix")
    prefix.trainable = False
    tail = keras.Model(cut, base.output, name="tail")
    if prefix.output_shape[1:3] != (GRID, GRID):
        raise ValueError("Unexpected spatial stride")
    return base, prefix, tail


def provenance(info, name):
    src = json.loads((PHASE7 / "recipe.json").read_text())["inputs"]
    return dict(name=name, manifest=info["manifest"], input_sha=src["hashes"]["resolution"],
                size=SIZE, cut=CUTS[name], views=["original", "horizontal_flip"])


def extract(name):
    start = time.monotonic()
    info, y, *_ = dataset()
    folder = ROOT / name
    folder.mkdir(exist_ok=True, parents=True)
    ready = folder / "ready.json"
    if ready.exists():
        checks = json.loads(ready.read_text())
        if checks["source"] != provenance(info, name):
            raise ValueError("Incompatible cache")
        for key, sha in checks["files"].items():
            if file_digest(folder / key) != sha:
                raise ValueError("Changed cache")
        print(name, "verified existing features", flush=True)
        return
    raw = images(info, len(y))
    configure(SEED)
    _, prefix, tail = backbone(name)
    print(name, prefix.output_shape, tail.output_shape, flush=True)
    print("Late layers", [l.name for l in tail.layers if l.trainable_weights][-28:], flush=True)

    @tf.function(input_signature=[tf.TensorSpec([None, SIZE, SIZE, 1], tf.uint8)])
    def forward(x):
        z = prefix(inputs(x, name), training=False)
        return z, tail(z, training=False)

    arrays = [np.lib.format.open_memmap(folder / f"{kind}.npy", mode="w+", dtype="float16",
              shape=(2*len(y), *model.output_shape[1:])) for kind, model in [("grid", prefix), ("pool", tail)]]
    for v in range(2):
        for i in range(0, len(y), 24):
            batch = raw[i:i+24]
            outputs = forward(batch if v == 0 else batch[:, :, ::-1, :])
            for a, t in zip(arrays, outputs):
                if "GPU:0" not in t.device:
                    raise RuntimeError("GPU extraction required")
                values = t.numpy()
                if not np.isfinite(values).all():
                    raise ValueError("Invalid features")
                pos = v*len(y)+i
                a[pos:pos+len(values)] = values
        print(name, "view", v+1, round(time.monotonic()-start, 1), "seconds", flush=True)
    for a in arrays:
        a.flush()
    files = {key: file_digest(folder / key) for key in ["grid.npy", "pool.npy"]}
    ready.write_text(json.dumps(dict(source=provenance(info, name), files=files), indent=2)+"\n")
    print(name, "cached", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=BACKBONES)
    extract(parser.parse_args().name)
