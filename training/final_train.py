"""Train 10x10 attention heads, then adapt the deepest ImageNet layers per fold."""
import argparse
import json
import time

import numpy as np
import tensorflow as tf

from training.final_data import GRID, ROOT, OUT, SIZE, WEIGHTS, images, load_targets
from training.final_features import backbone, inputs, provenance
from training.final_plan import PLAN
from training.finetune import configure
from training.phase5_data import dataset
from training.prepare import file_digest
from training.region_plan import BACKBONES, partition
from training.region_train import make_trainer, network

keras = tf.keras


def features(name, info, n):
    folder = ROOT / name
    ready = json.loads((folder / "ready.json").read_text())
    if ready["source"] != provenance(info, name):
        raise ValueError("Stale inputs")

    def read(key):
        path = folder / key
        if file_digest(path) != ready["files"][key]:
            raise ValueError("Mismatched feature data")
        values = np.load(path, mmap_mode="r")
        if len(values) != 2*n or values.dtype != np.float16:
            raise ValueError("Unexpected features")
        with tf.device("/GPU:0"):
            result = tf.constant(values)
        if "GPU:0" not in result.device:
            raise RuntimeError("Features must be on GPU")
        return result

    return tf.reshape(read("grid.npy"), [2*n, GRID*GRID, -1]), read("pool.npy")


def trainable_tail(tail, name):
    first = PLAN["fine"][name]["first"]
    active = False
    for layer in tail.layers:
        active |= layer.name.startswith(first)
        layer.trainable = active and not isinstance(layer, keras.layers.BatchNormalization)
    if not active or not tail.trainable_variables:
        raise ValueError(f"No matching layers for {first}")
    return [l.name for l in tail.layers if l.trainable_variables]


def train(name):
    info, y, fold, groups, _ = dataset()
    meta, masks, _ = load_targets(info, len(y))
    raw = images(info, len(y))
    run = WEIGHTS / name
    run.mkdir(exist_ok=True, parents=True)
    cfg = PLAN["fine"][name]
    plan = dict(PLAN, manifest=info["manifest"], targets=meta["sha256"])
    lock = OUT / "recipe.json"
    if lock.exists() and json.loads(lock.read_text()) != plan:
        raise ValueError("Incompatible recipe")
    lock.write_text(json.dumps(plan, indent=2)+"\n")
    cache_sha = file_digest(ROOT / name / "ready.json")
    start = time.monotonic()
    configure(PLAN["seed"])
    _, prefix, tail = backbone(name)
    layers = trainable_tail(tail, name)
    print(name, "tune", layers[0], "through", layers[-1], "layers", len(layers), flush=True)
    keras.mixed_precision.set_global_policy("float32")
    x, p = features(name, info, len(y))
    if tuple(prefix.output_shape[1:]) != (GRID, GRID, x.shape[-1]) or p.shape[-1] != tail.output_shape[-1]:
        raise ValueError("Feature shape mismatch")
    head = network(int(x.shape[-1]), int(p.shape[-1]), plan)
    warm = make_trainer(x, p, y, masks, plan, head=head)
    fine_plan = dict(plan, epochs=PLAN["fine_epochs"], batch=PLAN["fine_batch"], lr=cfg["lr"])
    tune = make_trainer(x, p, y, masks, fine_plan, head=head, tail=tail)
    kernel = next(v for v in tail.trainable_variables if len(v.shape) >= 2)
    original = kernel.numpy().copy()

    @tf.function(input_signature=[tf.TensorSpec([None, SIZE, SIZE, 1], tf.uint8)])
    def forward(batch):
        h = prefix(inputs(batch, name), training=False)
        pooled = tail(h, training=False)
        return head([tf.reshape(h, [-1, GRID*GRID, x.shape[-1]]), pooled], training=False)

    def verify(valid, logits, attention):
        ids = valid[:12]
        predictions, maps = [], []
        for i in range(0, len(ids), 2):
            batch = tf.constant(raw[ids[i:i+2]])
            s, a = forward(batch)
            t, b = forward(tf.reverse(batch, [2]))
            predictions.append((s.numpy()+t.numpy())*.5)
            maps.append((a.numpy().reshape(-1, GRID, GRID)+b.numpy().reshape(-1, GRID, GRID)[:, :, ::-1])*.5)
        output = np.concatenate(predictions)
        np.testing.assert_array_equal(output.argmax(1), logits[:len(ids)].argmax(1))
        delta = float(np.max(np.abs(output-logits[:len(ids)])))
        map_delta = float(np.max(np.abs(np.concatenate(maps)-attention[:len(ids)])))
        if not delta < .5 or not map_delta < .08:
            raise ValueError(f"Reload failed: {delta} / {map_delta}")
        return dict(verified=len(ids), max_logit_change=delta, max_attention_change=map_delta)

    print(name, "ready in", round(time.monotonic()-start, 1), "seconds", flush=True)
    logs = []
    for k in range(PLAN["folds"]):
        folder = run / str(k)
        folder.mkdir(exist_ok=True)
        record = folder / "fold.json"
        train_ids, valid = partition(fold, groups, (k,))
        if record.exists():
            log = json.loads(record.read_text())
            if log["plan"] != file_digest(lock) or log["cache"] != cache_sha or log["fold"] != k:
                raise ValueError("Stale fold")
            for key, sha in log["files"].items():
                if file_digest(folder / key) != sha:
                    raise ValueError("Checkpoint mismatch")
            logs.append(log)
            print(name, "verified existing fold", k+1, flush=True)
            continue
        start = time.monotonic()
        frozen_path = folder / "frozen.weights.h5"
        frozen, a, warm_history = warm(train_ids, valid, frozen_path)
        n0 = int(sum(frozen.argmax(1) == y[valid]))
        print(name, k+1, "frozen", n0, len(valid), round(time.monotonic()-start, 1), "seconds", flush=True)
        # Each call resets all tail variables and optimizer slots before the first update.
        scores, maps, ft_history = tune(train_ids, valid, None)
        change = float(np.linalg.norm(kernel.numpy()-original))
        if not np.isfinite(change) or change <= 0:
            raise ValueError("Backbone weights did not update")
        tail.save_weights(folder / "tail.weights.h5")
        head.save_weights(folder / "head.weights.h5")
        for v in tail.trainable_variables + head.trainable_variables:
            v.assign(tf.zeros_like(v))
        tail.load_weights(folder / "tail.weights.h5")
        head.load_weights(folder / "head.weights.h5")
        checks = verify(valid, scores, maps)
        np.savez(folder / "scores.npz", ids=valid, frozen=frozen, tuned=scores,
                 frozen_attention=a, tuned_attention=maps)
        files = {key: file_digest(folder / key) for key in
                 ("frozen.weights.h5", "tail.weights.h5", "head.weights.h5", "scores.npz")}
        log = dict(fold=k, name=name, cache=cache_sha, plan=file_digest(lock), files=files,
                   train=len(train_ids), count=len(valid), frozen_correct=n0,
                   supervised=int(sum(masks[train_ids].sum((1, 2)) > 0)),
                   tuned_correct=int(sum(scores.argmax(1) == y[valid])), kernel_l2_change=change,
                   warm_losses=warm_history[-1], fine_losses=ft_history, **checks)
        record.write_text(json.dumps(log, indent=2, allow_nan=False)+"\n")
        logs.append(log)
        print(name, k+1, "tuned", log["tuned_correct"], len(valid), "verified",
              round(time.monotonic()-start, 1), "seconds total", flush=True)
    summary = dict(layers=layers, parameters=sum(int(np.prod(v.shape)) for v in tail.trainable_variables),
                   folds=logs)
    (OUT / f"{name}.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(name, "complete", sum(r["tuned_correct"] for r in logs)/len(y), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=BACKBONES)
    train(parser.parse_args().name)
