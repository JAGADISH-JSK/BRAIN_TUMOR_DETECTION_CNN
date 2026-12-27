"""Render the grouped validation comparison from the aggregate report."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from training.phase5_data import RESULTS


def plot():
    data = json.loads((RESULTS / "report.json").read_text())
    methods = ["baseline", "finetuned", "combined"]
    names = ["Frozen features + SVM", "Fine-tuned DenseNet121", "DenseNet121 + specialist"]
    colors = ["#64748b", "#3f63bc", "#007365"]
    fig, (ax, table) = plt.subplots(1, 2, figsize=(12, 5.8), width_ratios=[1.25, 1])
    fig.subplots_adjust(left=.07, right=.97, bottom=.24, top=.73, wspace=.35)
    fig.suptitle("Phase 5   /   Grouped MRI validation", fontsize=18, weight="bold", y=.97)
    for j, (key, name, color) in enumerate(zip(methods, names, colors)):
        row = data[key]
        ax.scatter(np.arange(1, 6) + (j-1) * .14, row["fold_accuracy"], s=62,
                   color=color, label=f"{name}   {row['accuracy']:.2%}", zorder=3)
        ax.axhline(row["accuracy"], color=color, linewidth=1., linestyle=":", alpha=.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks(range(1, 6))
    ax.set_xlim(.55, 5.45)
    ax.grid(axis="y", color="#dee6ed")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_xlabel("Validation fold")
    ax.set_title("Accuracy by fold", pad=16, weight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,.905),
               ncol=3, frameon=False)
    values = np.array([[data[key]["recall"][name] for key in methods] for name in data["classes"]])
    table.imshow(values, cmap="Blues", vmin=.55, vmax=1., aspect="auto")
    table.set_title("Recall by class", pad=16, weight="bold")
    table.set_xticks(range(3), ["Baseline", "Fine-tuned", "With specialist"])
    table.set_yticks(range(4), ["Glioma", "Meningioma", "No tumor", "Pituitary"])
    table.tick_params(length=0, pad=8)
    for (i, j), value in np.ndenumerate(values):
        table.text(j, i, f"{value:.2%}", ha="center", va="center",
                   color="white" if value > .81 else "#112139", weight="bold")
    fig.text(.5, .082, "Dotted lines show pooled accuracy across 2,919 slices from 594 linked groups.",
             ha="center", fontsize=10, color="#31415b")
    fig.text(.5, .04, "Some patient IDs are unavailable. Both designated test sets remain reserved.",
             ha="center", fontsize=10, color="#31415b")
    fig.savefig(RESULTS / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    plot()
