"""Local MRI research workspace. Start with python -m backend.app."""
import json
import os
import threading
import time
from pathlib import Path

# Leave CPU and memory headroom for the browser on small laptops.
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from backend import config
from backend.model.gradcam import make_heatmap, overlay_png_base64
from backend.model.mc_dropout import normalized_entropy
from backend.model.research import ResearchModel
from backend.utils.preprocess import BadImageError, load_image

ROOT = Path(config.ROOT)
SAMPLE_DIR = ROOT / "prepared/kaggle/v2/Testing"
if not SAMPLE_DIR.is_dir():
    SAMPLE_DIR = ROOT / "data/Testing"
DIST = ROOT / "frontend/dist"
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024 + 65536
LOCK = threading.Lock()
SAMPLES = [
    "glioma/Te-gl_110.jpg", "meningioma/Te-me_100.jpg",
    "pituitary/Te-pi_10.jpg", "notumor/Te-no_10.jpg",
]
MODEL = None
NAME = None
REPORT = None
THRESHOLD = config.ENTROPY_THRESHOLD
CLASS_NAMES = config.CLASS_NAMES


def load_model():
    global MODEL, NAME, THRESHOLD, REPORT, CLASS_NAMES
    folder = ROOT / "weights/research"
    if (folder / "report.json").exists() and os.getenv("MRI_MODEL") != "legacy":
        MODEL = ResearchModel(folder)
        REPORT = MODEL.report
        NAME = REPORT["model"]
        THRESHOLD = MODEL.threshold
    elif Path(config.WEIGHTS_PATH).exists():
        import tensorflow as tf
        MODEL = tf.keras.models.load_model(config.WEIGHTS_PATH, compile=False)
        NAME = "ResNet50V2 (legacy)"
        if Path(config.CLASS_NAMES_PATH).exists():
            CLASS_NAMES = json.loads(Path(config.CLASS_NAMES_PATH).read_text())
    if MODEL is not None:
        infer(np.zeros((1, 224, 224, 3), dtype="float32"))
        print(f"Ready. {NAME}", flush=True)


def infer(batch):
    if isinstance(MODEL, ResearchModel):
        return MODEL.predict(batch)
    probs = MODEL(batch, training=False).numpy()[0]
    return probs, make_heatmap(MODEL, batch, int(probs.argmax()))


@app.get("/")
def index():
    if (DIST / "index.html").exists():
        return send_from_directory(DIST, "index.html")
    return jsonify(message="Build the frontend with npm run build or use the Vite dev server.")


@app.get("/assets/<path:name>")
def asset(name):
    return send_from_directory(DIST / "assets", name)


@app.get("/health")
def health():
    samples = [i for i, p in enumerate(SAMPLES) if (SAMPLE_DIR / p).is_file()]
    return jsonify(status="ok", model_loaded=MODEL is not None, classes=CLASS_NAMES,
                   model=NAME, report=REPORT, samples=samples,
                   sample_labels={i: SAMPLES[i].split("/")[0] for i in samples})


@app.get("/samples/<int:index>")
def sample(index):
    if index >= len(SAMPLES):
        return jsonify(error="Sample unavailable."), 404
    return send_from_directory(SAMPLE_DIR, SAMPLES[index])


@app.post("/predict")
def predict():
    if MODEL is None:
        return jsonify(error="No model loaded. Train a model and restart the server."), 503
    file = request.files.get("image")
    if file is None:
        return jsonify(error="Select one MRI slice."), 400
    raw = file.read()
    if len(raw) > 8 * 1024 * 1024:
        return too_large(None)
    try:
        batch, rgb = load_image(raw)
    except BadImageError as exc:
        return jsonify(error=str(exc)), 400

    start = time.perf_counter()
    with LOCK:
        probs, heatmap = infer(batch)
    idx = int(np.argmax(probs))
    entropy = float(normalized_entropy(probs))
    response = jsonify(
        model=NAME, label=CLASS_NAMES[idx], confidence=float(probs[idx]),
        uncertainty=entropy, threshold=THRESHOLD, needs_review=entropy > THRESHOLD,
        probabilities=dict(zip(CLASS_NAMES, map(float, probs))),
        heatmap=overlay_png_base64(heatmap, rgb) if heatmap.max() > 0 else None,
        seconds=round(time.perf_counter() - start, 2),
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large. The limit is 8 MB."), 413


load_model()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
