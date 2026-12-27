"""Frozen ImageNet encoder shared by fitting and inference."""
import tensorflow as tf


def encoder(weights="imagenet"):
    base = tf.keras.applications.ResNet50V2(
        include_top=False, weights=weights, input_shape=(224, 224, 3))
    model = tf.keras.Model(base.input, [
        base.get_layer("conv4_block6_preact_relu").output, base.output])
    model.trainable = False
    return model


def pool(maps):
    return tf.concat([tf.reduce_mean(m, axis=(1, 2)) for m in maps], axis=1)


def encode(model, pixels):
    return pool(model(tf.cast(pixels, tf.float32) / 127.5 - 1., training=False))
