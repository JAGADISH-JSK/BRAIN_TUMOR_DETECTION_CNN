"""Aggregate validation results and private, consistently selected examples."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from backend.config import CLASS_NAMES
from training.grouped_pilot import PILOT
from training.region_plan import BACKBONES, CONTROL
from training.region_sources import OUT, ROOT, WEIGHTS

INK, BLUE, TEAL = "#193251", "#365dae", "#067263"


def plot():
    report = json.loads((OUT / "report.json").read_text())
    data = report["models"]
    keys = ["prior", CONTROL, *BACKBONES, "equal", "weighted", "prior_plus_weighted"]
    labels = ["Previous ensemble", "DenseNet · no masks", "DenseNet121",
              "EfficientNetV2-B0", "ConvNeXt-Tiny", "Regions · equal",
              "Regions · learned", "Previous + learned"]
    fig = plt.figure(figsize=(13.2, 6.75))
    fig.text(.05, .92, "Phase 7    /    Tumor-region supervision", color=INK, size=20, weight="bold")
    fig.text(.05, .86, "2,919 development slices   ·   594 linked groups   ·   5 grouped validation folds",
             color=INK, size=11)
    ax = fig.add_axes([.245, .215, .41, .523])
    ax.set_ylim(-.5, 7.5)
    x = [100*data[k]["accuracy"] for k in keys]
    lo, hi = min(89, int(min(x))-1), max(96, int(max(x))+2)
    ax.set_xlim(lo, hi)
    ax.axvline(x[0], linestyle=":", color=INK, alpha=.6)
    ax.axvline(95, linestyle="--", color="#aa5535")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=INK)
    ax.grid(axis="x", color="#dae4ef", alpha=.7)
    ax.set_axisbelow(True)
    for j, title in enumerate(["Model", "Grouped accuracy", "Macro F1", "Fixed / 82", "False no tumor"]):
        fig.text([.05, .245, .721, .808, .916][j], .777, title, color=INK, size=10,
                 weight="bold", ha="left" if j < 2 else "center")
    for i, key in enumerate(keys):
        y = 7-i
        c = INK if i < 2 else BLUE if i < 5 else TEAL
        m = data[key]
        ax.plot([lo, x[i]], [y, y], lw=3, color=c, alpha=.28)
        ax.scatter(x[i], y, color=c, s=58, zorder=3)
        ax.annotate(f"{x[i]:.2f}%", (x[i], y), xytext=(10, 0), textcoords="offset points",
                    color=c, va="center", weight="bold", size=10)
        for j, value in enumerate([labels[i], f"{m['macro_f1']:.2%}", m["corrected_82"], m["false_no_tumor"]]):
            fig.text([.05, .721, .808, .916][j], .215+.523*(y+.5)/8, str(value),
                     color=c, size=10.5, va="center", ha="left" if not j else "center")
    fig.text(.05, .093, "The dashed line marks the 95% goal. Fixed / 82 counts the shared glioma–meningioma errors now classified correctly.",
             color=INK, size=10)
    fig.text(.05, .046, "False no tumor counts tumor-labeled slices predicted as no tumor. Both reserved test sets remain untouched.",
             color=INK, size=10)
    fig.savefig(OUT / "comparison.png", dpi=150)
    plt.close(fig)


def examples():
    # Private local diagnostic. Select the first masked row of each fold, regardless of outcome.
    with np.load(WEIGHTS / "oof.npz") as d, np.load(ROOT / "targets.npz") as targets:
        maps, masks = d["attention"], targets["masks"]
        folds, y, pred = d["fold"], d["y"], d["weighted"].argmax(1)
    scans = np.memmap(PILOT / "development.bin", mode="r", dtype="uint8",
                      shape=(len(y), 224, 224, 3))
    fig, axes = plt.subplots(3, 5, figsize=(12.6, 8))
    fig.subplots_adjust(left=.145, right=.985, top=.835, bottom=.098, wspace=.06, hspace=.08)
    fig.text(.035, .935, "Region attention on held-out scans", size=19, color=INK, weight="bold")
    fig.text(.035, .888, "First annotated slice in each validation fold   ·   Local research examples   ·   7 × 7 grid", size=11, color=INK)
    for k in range(5):
        i = np.flatnonzero((folds == k) & (masks.sum((1, 2)) > 0))[0]
        for r, layer in enumerate([None, masks[i], maps[i]]):
            ax = axes[r, k]
            ax.imshow(scans[i])
            if layer is not None:
                ax.imshow(layer, extent=(-.5, 223.5, 223.5, -.5), interpolation="nearest",
                          cmap="inferno", alpha=.8*layer/layer.max(), vmin=0, vmax=layer.max())
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if k == 0:
                ax.set_ylabel(["Input", "Mask coverage", "Model attention"][r], color=INK,
                              rotation=0, ha="right", va="center", labelpad=10)
        axes[0, k].set_title(f"Fold {k+1} · {CLASS_NAMES[y[i]]}", size=10, color=INK)
        axes[-1, k].set_xlabel(f"Predicted {CLASS_NAMES[pred[i]]}", size=10, color=INK)
    fig.text(.035, .018, "Each overlay uses its own intensity scale. The model predicts a class and a coarse attention map. It does not delineate tumor boundaries.", size=9, color=INK)
    fig.savefig(ROOT / "attention.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    plot()
    examples()
