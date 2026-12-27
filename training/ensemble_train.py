"""Fit the two new ImageNet backbones on the existing five Kaggle folds."""
import argparse
import json
import time

import numpy as np
import tensorflow as tf

from backend.config import CLASS_NAMES
from training.ensemble_models import CONV, EFF, MODELS, network
from training.finetune import configure
from training.grouped_pilot import FOLDS
from training.phase5 import predict_views, trainer
from training.phase5_data import CACHE, RESULTS, SEED, VIEWS, WEIGHTS, dataset
from training.prepare import file_digest

OUTPUT = WEIGHTS / "ensemble"
REPORTS = RESULTS / "ensemble"
PLAN = dict(seed=SEED, views=VIEWS, head_epochs=10, head_lr=.003, head_batch=128,
            fine_epochs=6, fine_batch=48,
            models={EFF: dict(cut="block6a_project_bn", lr=.00007),
                    CONV: dict(cut="convnext_tiny_downsampling_block_2", lr=.00002)},
            classes=CLASS_NAMES, folds=FOLDS, vote="mean_softmax",
            primary="three_backbones", specialist_weight=.4)


def cached(name, info, n):
    folder = CACHE / name
    ready = json.loads((folder / "ready.json").read_text())
    if ready["manifest"] != info["manifest"] or ready["backbone"] != name:
        raise ValueError("Feature cache mismatch")

    def load(key):
        path = folder / key
        if file_digest(path) != ready["files"][key]:
            raise ValueError(f"Corrupt features: {key}")
        x = np.load(path, mmap_mode="r")
        if len(x) != n or x.dtype != np.float16:
            raise ValueError(f"Unexpected features: {key}")
        return x

    def blocks(kind):
        values = np.concatenate([load(f"{kind}{i}.npy") for i in range(VIEWS)])
        with tf.device("/GPU:0"):
            return tf.constant(values)

    return blocks("block"), blocks("pool")


def train(name):
    info, y, folds, _, _ = dataset()
    configure(SEED)
    folder = REPORTS / name
    folder.mkdir(exist_ok=True, parents=True)
    recipe = dict(**PLAN, manifest=info["manifest"])
    lock = REPORTS / "recipe.json"
    if lock.exists() and json.loads(lock.read_text()) != recipe:
        raise ValueError("Recipe or manifest changed")
    lock.write_text(json.dumps(recipe, indent=2) + "\n")
    prefix, _, head, tune, full = network(name)
    config = PLAN["models"][name]
    if prefix.layers[-1].name != config["cut"]:
        raise ValueError("Wrong backbone split")
    initial = tune.get_weights()
    x, pooled = cached(name, info, len(y))
    labels = np.tile(y, VIEWS)
    fit_head = trainer(head, PLAN["head_lr"])
    fit_tune = trainer(tune, config["lr"])
    for k in range(FOLDS):
        run = OUTPUT / name / f"fold-{k}"
        run.mkdir(exist_ok=True, parents=True)
        done = folder / f"fold-{k}.json"
        if done.exists():
            for filename, sha in json.loads(done.read_text())["files"].items():
                if file_digest(run / filename) != sha:
                    raise ValueError("Existing checkpoint mismatch")
            continue
        start = time.monotonic()
        train_ids = np.flatnonzero(np.tile(folds != k, VIEWS)).astype("int32")
        valid = np.flatnonzero(folds == k).astype("int32")
        print("Fold", k+1, "training", len(train_ids)//VIEWS, "validation", len(valid), flush=True)
        tune.set_weights(initial)
        seed = SEED + 10*k
        history = dict(head=fit_head(pooled, train_ids, labels, PLAN["head_epochs"],
                                     PLAN["head_batch"], seed, "head"))
        history["fine"] = fit_tune(x, train_ids, labels, PLAN["fine_epochs"],
                                   PLAN["fine_batch"], seed+1, "fine")
        scores = predict_views(tune, x, valid, len(y))
        if scores.shape != (len(valid), 4) or not np.isfinite(scores).all():
            raise ValueError("Invalid predictions")
        # Only the tail and head change. The ImageNet prefix is shared across folds.
        tune.save_weights(run / "tuned.weights.h5")
        np.savez(run / "scores.npz", indices=valid, primary=scores)
        files = {p: file_digest(run / p) for p in ("tuned.weights.h5", "scores.npz")}
        accuracy = float(np.mean(scores.argmax(1) == y[valid]))
        record = dict(fold=k, name=name, train=len(train_ids)//VIEWS, count=len(valid),
                      accuracy=accuracy, history=history, files=files,
                      seconds=round(time.monotonic()-start, 2))
        done.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print("Saved fold", k+1, "accuracy", accuracy, "seconds", record["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MODELS)
    train(parser.parse_args().name)
