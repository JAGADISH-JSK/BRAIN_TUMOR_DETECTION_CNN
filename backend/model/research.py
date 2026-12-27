"""Serve the frozen encoder and the selected one-vs-rest support vector machines."""
import json

import numpy as np
import tensorflow as tf

from backend.config import CLASS_NAMES
from backend.model.features import encoder, pool


class ResearchModel:
    def __init__(self, folder):
        self.encoder = encoder(None)
        self.encoder.load_weights(folder / "encoder.weights.h5")
        with np.load(folder / "head.npz") as head:
            if head["classes"].tolist() != CLASS_NAMES:
                raise ValueError("Unexpected label order")
            self.refs = tf.constant(head["refs"])
            self.dual = tf.constant(head["dual"])
            self.bias = tf.constant(head["bias"])
            self.mid = float(head["mid"])
            self.gamma = float(head["gamma"])
            self.temp = float(head["temp"])
            self.threshold = float(head["threshold"])
        self.report = json.loads((folder / "report.json").read_text())

    def scores(self, features):
        blocks = tf.split(tf.sqrt(tf.maximum(features, 1e-12)), [1024, 2048], axis=1)
        parts = [tf.math.l2_normalize(b, axis=1) * tf.sqrt(w)
                 for b, w in zip(blocks, [self.mid, 1 - self.mid])]
        dot = tf.matmul(tf.concat(parts, axis=1), self.refs, transpose_b=True)
        k = tf.exp(self.gamma * (dot - 1)) if self.gamma else dot
        return tf.matmul(k, self.dual) + self.bias

    @tf.function(input_signature=[tf.TensorSpec((1, 224, 224, 3), tf.float32)])
    def feature_maps(self, batch):
        return self.encoder(batch / 127.5 - 1., training=False)

    def predict(self, batch):
        maps = self.feature_maps(batch)
        # Treat the two pooled branches as separate inputs to the classifier.
        with tf.GradientTape() as tape:
            tape.watch(maps)
            scores = self.scores(pool(maps))
            score = tf.reduce_max(scores, axis=1)
        gradients = tape.gradient(score, maps)
        cams = []
        for feature, grad in zip(maps, gradients):
            weights = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
            cam = tf.reduce_sum(feature * weights, axis=-1, keepdims=True)
            cams.append(tf.image.resize(cam, (224, 224)))
        cam = tf.nn.relu(tf.add_n(cams))[0, :, :, 0].numpy()
        return tf.nn.softmax(scores / self.temp).numpy()[0], cam / (cam.max() + 1e-10)
