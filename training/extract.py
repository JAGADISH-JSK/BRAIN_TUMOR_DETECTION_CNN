"""Cache label-independent features. No split selection or fitting happens here."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf

from backend.model.features import encoder, encode
from backend.utils.preprocess import load_image
from training.dedupe import images


def extract(root, output, batch_size=24):
    paths = images(root)
    output.mkdir(parents=True, exist_ok=True)
    model = encoder()
    model.save_weights(output / "encoder.weights.h5")

    @tf.function(reduce_retracing=True)
    def forward(x):
        return encode(model, x)

    features, hashes = [], []
    for start in range(0, len(paths), batch_size):
        pixels = []
        for path in paths[start:start+batch_size]:
            rgb = load_image(path.read_bytes())[1]
            hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
            pixels.append(rgb)
        features.append(forward(tf.convert_to_tensor(np.stack(pixels))).numpy())
        if start % (batch_size * 10) == 0:
            print(start + len(pixels), "/", len(paths), flush=True)
    np.savez(output / "features.npz", x=np.concatenate(features), hashes=hashes,
             paths=[p.relative_to(root).as_posix() for p in paths])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("weights/research"))
    args = parser.parse_args()
    extract(args.data_dir, args.output)
