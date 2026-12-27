"""Validate the grouped pilot and cache only fixed ImageNet representations."""
import json
from pathlib import Path

import numpy as np

from backend.config import CLASS_NAMES, IMG_SIZE
from training.grouped_pilot import FOLDS, PILOT, RESULTS as PRIOR, development, study_rows
from training.prepare import file_digest

CACHE = Path("prepared/phase5")
WEIGHTS = Path("weights/phase5")
RESULTS = Path("results/phase5")
SEED = 142
VIEWS = 4


def dataset():
    info = json.loads((PRIOR / "groups.json").read_text())
    path = PILOT / "development.json"
    if file_digest(path) != info["manifest"]:
        raise ValueError("Changed development inventory")
    rows = json.loads(path.read_text())
    n = info["kaggle_development"]
    if rows[:n] != development(study_rows()) or len(rows) != n + sum(info["external_train"].values()):
        raise ValueError("Could not reproduce the grouped split")
    rows = rows[:n]
    y = np.array([CLASS_NAMES.index(r["label"]) for r in rows], dtype=np.int32)
    fold = np.array([r["fold"] for r in rows])
    group = np.array([r["component"] for r in rows])
    if CLASS_NAMES[:2] != ["glioma", "meningioma"] or set(fold) != set(range(FOLDS)):
        raise ValueError("Unexpected label or fold order")
    for k in range(FOLDS):
        if np.intersect1d(group[fold == k], group[fold != k]).size:
            raise ValueError("Shared groups")
    with np.load(PILOT / "predictions.npz") as data:
        np.testing.assert_array_equal(y, data["y"])
        np.testing.assert_array_equal(fold, data["fold"])
        baseline = data["kaggle"].copy()
    prior = json.loads((PRIOR / "comparison.json").read_text())
    if prior["manifest"] != info["manifest"] or int(sum(baseline == y)) != prior["kaggle"]["correct"]:
        raise ValueError("Baseline mismatch")
    return info, y, fold, group, baseline


def extract(name="densenet121", cache=CACHE):
    import tensorflow as tf
    from training.finetune import build, configure
    from training.robust import normalize, transform, inputs

    info, y, _, _, _ = dataset()
    path = PILOT / "development.bin"
    if file_digest(path) != info["data"]:
        raise ValueError("Changed development images")
    cache.mkdir(exist_ok=True, parents=True)
    if (cache / "ready.json").exists():
        raise FileExistsError("Features already prepared")
    configure(SEED)
    if name == "densenet121":
        prefix, tail, _, _, _ = build(name)
    else:
        from training.ensemble_models import network
        prefix, tail, _, _, _ = network(name)

    @tf.function(input_signature=[tf.TensorSpec((None, IMG_SIZE, IMG_SIZE, 3), tf.uint8),
                                  tf.TensorSpec((2,), tf.int32)])
    def compute(rgb, key):
        x = normalize(rgb)
        def augmented():
            smooth = tf.nn.avg_pool2d(x, 9, 1, "SAME")
            sharp = tf.clip_by_value(x + .45 * (x - smooth), 0., 1.)
            return transform(tf.where(key[0] == 3, sharp, x), key + [SEED, 0])
        x = tf.case([(key[0] == 0, lambda: x), (key[0] == 1, lambda: tf.reverse(x, [2]))],
                    default=augmented)
        rgb_input = inputs(x) if name == "densenet121" else tf.image.grayscale_to_rgb(255. * x)
        h = prefix(rgb_input, training=False)
        return h, tail(h, training=False)

    raw = np.memmap(path, dtype=np.uint8, mode="r", shape=(len(y), IMG_SIZE, IMG_SIZE, 3))
    files = {}
    for view in range(VIEWS):
        blocks, pooled = [], []
        for start in range(0, len(y), 24):
            h, z = compute(raw[start:start+24], tf.constant([view, start]))
            if "GPU:0" not in h.device or "GPU:0" not in z.device:
                raise RuntimeError("Expected GPU execution")
            blocks.append(h.numpy())
            pooled.append(z.numpy())
            if start % 960 == 0:
                print("View", view + 1, "row", start, flush=True)
        for key, arrays in [("block", blocks), ("pool", pooled)]:
            out = cache / f"{key}{view}.npy"
            values = np.concatenate(arrays)
            if not np.isfinite(values).all():
                raise ValueError("Invalid features")
            np.save(out, values)
            files[out.name] = file_digest(out)
    (cache / "ready.json").write_text(json.dumps(dict(manifest=info["manifest"], files=files,
                                                      backbone=name)))
    print("Verified and cached", len(y), "slices,", VIEWS, "views each", flush=True)


if __name__ == "__main__":
    extract()
