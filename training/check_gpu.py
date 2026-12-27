"""Verify CUDA computations and the actual MRI pipeline. No optimizer or saved model."""
import argparse
import gc
import json
from pathlib import Path

import tensorflow as tf

from backend.config import CLASS_NAMES, IMG_SIZE
from training.inputs import BACKBONES, DEFAULT_INPUTS, load_split, training_weights


def check(folder, names, imagenet, batch_size):
    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("No TensorFlow GPU. Check the WSL environment and CUDA installation.")
    tf.config.experimental.set_memory_growth(devices[0], True)
    details = tf.config.experimental.get_device_details(devices[0])
    print("TensorFlow", tf.__version__, details, flush=True)
    with tf.device("/GPU:0"):
        x = tf.ones([128, 128])
        product = tf.matmul(x, x)
    if "GPU:0" not in product.device or float(product[0, 0]) != 128.:
        raise RuntimeError("GPU matrix calculation failed")
    print("Matrix check passed on", product.device, flush=True)
    print("Train-only class weights", training_weights(folder), flush=True)
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    for name in names:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        ds = load_split("train", name, folder, batch_size=batch_size, augment=True)
        images, labels = next(iter(ds))
        tf.debugging.assert_shapes([(images, (batch_size, IMG_SIZE, IMG_SIZE, 3))])
        tf.debugging.assert_less(labels, len(CLASS_NAMES))
        base = BACKBONES[name](include_top=False, pooling="avg",
                              input_shape=(IMG_SIZE, IMG_SIZE, 3),
                              weights="imagenet" if imagenet else None)
        # Backpropagate through a real convolution and a temporary four-class head.
        base.trainable = True
        last = next(layer for layer in reversed(base.layers) if isinstance(layer, tf.keras.layers.Conv2D))
        for layer in base.layers:
            layer.trainable = layer is last
        head = tf.keras.layers.Dense(len(CLASS_NAMES), dtype="float32")
        with tf.GradientTape() as tape:
            features = base(images, training=False)
            logits = head(features)
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels, logits))
        grad = tape.gradient(loss, last.kernel)
        if grad is None or "GPU:0" not in grad.device or "GPU:0" not in features.device:
            raise RuntimeError(f"{name}: convolution or gradients did not run on GPU")
        tf.debugging.assert_all_finite(grad, "Invalid gradients")
        tf.debugging.assert_all_finite(logits, "Invalid outputs")
        info = tf.config.experimental.get_memory_info("GPU:0")
        print(json.dumps(dict(backbone=name, weights="imagenet" if imagenet else "random",
                              batch=batch_size, shape=logits.shape.as_list(), device=grad.device,
                              peak_MiB=round(info["peak"] / 1024**2))), flush=True)
        del last, layer, features, head, grad, base, ds, tape, images, logits, loss
        gc.collect()
    print("PASS. No optimizer steps or checkpoint writes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--backbone", choices=[*BACKBONES, "all"], default="efficientnet_b0")
    parser.add_argument("--imagenet", action="store_true", help="Download/cache official Keras weights")
    args = parser.parse_args()
    check(args.folder, list(BACKBONES) if args.backbone == "all" else [args.backbone],
          args.imagenet, args.batch_size)
