"""Plot the validation trajectories and held-out confusion matrix from a completed run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

NAMES = {"efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet121",
         "efficientnet_v2_b0": "EfficientNetV2-B0"}
LABELS = {"glioma": "Glioma", "meningioma": "Meningioma",
          "notumor": "No tumor", "pituitary": "Pituitary"}


def plot(folder):
    report = json.loads((folder / "report.json").read_text())
    selection = json.loads((folder / "selection.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
    fig.suptitle("Brain MRI classification   /   Kaggle v2", fontsize=17, weight="bold")
    ax, matrix = axes
    for name, color in zip(NAMES, ["#02756b", "#3e5eb5", "#ba5711"]):
        points = json.loads((folder / f"{name}.json").read_text())
        head_count = sum(p["stage"] == "head" for p in points)
        xs = [p["epoch"] - head_count if p["stage"] == "head" else p["epoch"] for p in points]
        ys = [p["macro_f1"] for p in points]
        ax.plot(xs, ys, ".-", color=color, label=NAMES[name], linewidth=1.8)
        best = selection["candidates"][name]["best"]
        i = points.index(best)
        ax.scatter(xs[i], ys[i], s=74, edgecolor="white", color=color, zorder=4)
    ax.axvline(.5, color="#62748a", linestyle="--", linewidth=1)
    ax.set_title("Validation macro F1 by epoch", pad=16, weight="bold")
    ax.set_xticks([-11, -9, -6, -3, 0, 1, 3, 6, 9, 12],
                  ["1", "3", "6", "9", "12", "1", "3", "6", "9", "12"])
    ax.text(.26, -.12, "Classifier epoch", ha="center", transform=ax.transAxes)
    ax.text(.74, -.12, "Fine-tuning epoch", ha="center", transform=ax.transAxes)
    ax.set_xlim(-12, 13)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color="#dae4ed")
    ax.legend(loc="lower right", framealpha=.95)
    labels = [LABELS[k] for k in report["classes"]]
    counts = np.array(report["test"]["matrix"])
    normalized = counts / counts.sum(1, keepdims=True)
    matrix.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    matrix.set_xticks(range(len(labels)), labels, rotation=23, ha="right")
    matrix.set_yticks(range(len(labels)), labels)
    for i, j in np.ndindex(counts.shape):
        matrix.text(j, i, f"{counts[i,j]}\n{normalized[i,j]:.1%}", ha="center", va="center",
                    color="white" if normalized[i,j] > .5 else "#173453", fontsize=11)
    matrix.set_title(f"{NAMES[report['backbone']]} on {counts.sum():,} test slices", pad=16, weight="bold")
    matrix.set_xlabel("Predicted class")
    matrix.set_ylabel("Dataset label")
    fig.savefig(folder / "evaluation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/transfer-v1"))
    plot(parser.parse_args().results)
