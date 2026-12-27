"""ImageNet networks for Phase 5 steps 5 and 6."""
import argparse

import numpy as np
import tensorflow as tf
from tensorflow import keras

from backend.config import IMG_SIZE
from training.finetune import build, configure, split_backbone
from training.phase5_data import CACHE, SEED, extract

EFF = "efficientnet_v2_b0"
CONV = "convnext_tiny"
MODELS = (EFF, CONV)


def depthwise_model(base):
    """Use the native depthwise op for 7x7 convolutions with one channel per group."""
    def clone(layer):
        if isinstance(layer, keras.layers.Conv2D) and layer.groups > 1:
            if layer.groups != layer.filters or layer.kernel.shape[2] != 1:
                raise ValueError("Expected depth multiplier 1")
            return keras.layers.DepthwiseConv2D(
                layer.kernel_size, padding=layer.padding, strides=layer.strides,
                activation=layer.activation, use_bias=layer.use_bias, name=layer.name)
        return layer.__class__.from_config(layer.get_config())

    result = keras.models.clone_model(base, clone_function=clone)
    for layer in result.layers:
        if not layer.weights:
            continue
        values = base.get_layer(layer.name).get_weights()
        if isinstance(layer, keras.layers.DepthwiseConv2D):
            values[0] = values[0].transpose(0, 1, 3, 2)
        layer.set_weights(values)
    return result


def convnext():
    return keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", pooling="avg",
        input_shape=(IMG_SIZE, IMG_SIZE, 3))


def network(name):
    if name == EFF:
        return build(name)
    if name != CONV:
        raise ValueError(name)
    return split_backbone(depthwise_model(convnext()), name, "convnext_tiny_downsampling_block_2")


def verify_convnext():
    configure(SEED)
    base = convnext()
    optimized = depthwise_model(base)
    if optimized.count_params() != base.count_params():
        raise ValueError("ConvNeXt parameter mismatch")
    sample = tf.random.stateless_uniform((2, IMG_SIZE, IMG_SIZE, 3), [SEED, 1], maxval=255.)
    original = tf.cast(base(sample, training=False), tf.float32)
    result = tf.cast(optimized(sample, training=False), tf.float32)
    cosine = tf.reduce_sum(tf.math.l2_normalize(original, 1) * tf.math.l2_normalize(result, 1), 1)
    print("ConvNeXt parameters", base.count_params(), "cosine similarity", cosine.numpy(), flush=True)
    if not np.all(cosine.numpy() > .999):
        raise ValueError("ConvNeXt ImageNet output mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(*MODELS, "verify"))
    args = parser.parse_args()
    if args.name == "verify":
        verify_convnext()
    else:
        extract(args.name, CACHE / args.name)
