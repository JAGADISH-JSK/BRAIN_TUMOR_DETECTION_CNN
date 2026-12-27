import io
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from backend.config import CLASS_NAMES
from backend.utils.preprocess import BadImageError, load_image
from training.dedupe import groups_for, partition
from training.fit import kernel, transform, train_svm


class PipelineTests(unittest.TestCase):
    def test_preprocessing(self):
        buf = io.BytesIO()
        Image.fromarray(np.arange(4096, dtype=np.uint8).reshape(64, 64)).save(buf, "PNG")
        batch, rgb = load_image(buf.getvalue())
        self.assertEqual(batch.shape, (1, 224, 224, 3))
        np.testing.assert_array_equal(batch[0], rgb)
        self.assertRaises(BadImageError, load_image, b"junk")
        for fmt, size in [("GIF", 64), ("PNG", 8), ("PNG", 64)]:
            buf = io.BytesIO()
            Image.new("L", (size, size)).save(buf, fmt)
            self.assertRaises(BadImageError, load_image, buf.getvalue())

    def test_mirror_groups(self):
        x, y = np.random.default_rng(42).integers(0, 256, size=(2, 48, 48))
        ids = groups_for(np.stack([x, y, x[:, ::-1], y]))
        self.assertEqual(ids[0], ids[2])
        self.assertEqual(ids[1], ids[3])
        self.assertNotEqual(ids[0], ids[1])

    def test_partition(self):
        names = [f"Training/{label}/{i}.jpg" for label in CLASS_NAMES for i in range(16)]
        names.append("Testing/glioma/test.jpg")
        groups = np.arange(len(names))
        groups[-1] = groups[0]
        groups[16] = groups[1]  # conflicting labels
        split = partition(names, groups)
        used = np.concatenate([split["train"], split["validation"]])
        self.assertTrue({0, 1, 16, 64}.isdisjoint(used))
        np.testing.assert_array_equal(split["overlap"], [0])
        self.assertTrue(set(split["train"]).isdisjoint(split["validation"]))

    def test_svm_class_order(self):
        y = np.repeat(np.arange(4), 3)
        gram = (y[:, None] == y).astype("float32")
        dual, bias = train_svm(gram, y, 2., np.arange(len(y)))
        np.testing.assert_array_equal((gram @ dual + bias).argmax(1), y)

    @unittest.skipUnless(Path("weights/research/report.json").exists(), "Requires fitted research model")
    def test_serving_and_training_agree(self):
        from backend.app import app, SAMPLES
        from scipy.special import softmax

        folder = Path("weights/research")
        head = dict(np.load(folder / "head.npz"))
        features = dict(np.load(folder / "features.npz"))
        client = app.test_client()
        self.assertEqual(client.post("/predict").status_code, 400)
        self.assertEqual(client.get("/samples/99").status_code, 404)
        self.assertEqual(client.post("/predict", data={"image": (io.BytesIO(b"bad"), "x.png")}).status_code, 400)
        for i, path in enumerate(SAMPLES):
            sample = client.get(f"/samples/{i}")
            with sample:
                result = client.post("/predict", data={"image": (io.BytesIO(sample.data), "x.jpg")})
            self.assertEqual(result.status_code, 200)
            row = features["x"][features["paths"] == "Testing/" + path]
            k = kernel(transform(row, head["mid"]) @ head["refs"].T, head["gamma"])
            expected = softmax((k @ head["dual"] + head["bias"]) / head["temp"])[0]
            actual = [result.json["probabilities"][key] for key in CLASS_NAMES]
            # Batched TF graph and individual eager calls use different float32
            # reduction orders. Allow half a displayed unit (0.05 percentage points).
            np.testing.assert_allclose(expected, actual, atol=5e-4, rtol=0)
            self.assertEqual(result.json["label"], CLASS_NAMES[expected.argmax()])
            self.assertEqual(result.json["needs_review"], result.json["uncertainty"] > head["threshold"])
            print(path, result.json["label"], result.json["confidence"], bool(result.json["heatmap"]))
