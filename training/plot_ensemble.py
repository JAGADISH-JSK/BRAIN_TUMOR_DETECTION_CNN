"""Plot the primary comparison and class trade-offs from aggregate metrics."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from training.ensemble_report import CONV, DENSE, EFF, PREVIOUS, PRIMARY, REPORTS, ROUTED

ROWS = [(PREVIOUS, "DenseNet121 + specialist"),
        (DENSE, "DenseNet121"),
        (EFF, "EfficientNetV2-B0"),
        (CONV, "ConvNeXt-Tiny"),
        ("two_new", "EfficientNetV2 + ConvNeXt"),
        (PRIMARY, "Three-model average"),
        (ROUTED, "Average + specialist")]


def plot():
    report = json.loads((REPORTS / "report.json").read_text())
    models = report["models"]
    fig, (ax, table) = plt.subplots(1, 2, figsize=(13, 6.2), width_ratios=[1.1, 1])
    fig.subplots_adjust(left=.205, right=.975, bottom=.235, top=.75, wspace=.14)
    fig.suptitle("Phase 5   /   GPU ensemble comparison", fontsize=18, weight="bold", y=.97)
    fig.text(.5, .87, "Five grouped validation folds     ·     2,919 MRI slices     ·     594 linked groups",
             ha="center", color="#304a65", fontsize=11)
    values = []
    for i, (key, label) in enumerate(ROWS):
        row = models[key]
        acc = row["accuracy"]
        col = {PRIMARY: "#00796b", PREVIOUS: "#425872"}.get(key, "#5078bd")
        ax.scatter(row["fold_accuracy"], np.full(5, i), color=col, s=33, alpha=.42, zorder=3)
        ax.scatter(acc, i, color=col, edgecolors="white", s=95, marker="D", zorder=4)
        ax.text(1.02, i, f"{acc:.2%}", ha="right", va="center",
                weight="bold" if key in (PRIMARY, PREVIOUS) else "normal", color=col,
                transform=ax.get_yaxis_transform())
        values.append([row["recall"][k] for k in report["classes"]])
    ax.set_yticks(range(len(ROWS)), [label for _, label in ROWS])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_ylim(len(ROWS)-.5, -.5)
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax + (xmax-xmin)*.26)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2eaf2")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("Validation accuracy", pad=14, weight="bold")
    table.set_title("Recall by class", pad=14, weight="bold")
    table.imshow(values, aspect="auto", cmap="Blues", vmin=.6, vmax=1.)
    for (i, j), v in np.ndenumerate(values):
        table.text(j, i, f"{v:.1%}", ha="center", va="center",
                   color="white" if v > .83 else "#081f30", fontsize=10)
    table.set_yticks([])
    table.set_xticks(range(4), ["Glioma", "Meningioma", "No tumor", "Pituitary"])
    table.tick_params(length=0, pad=6)
    fig.text(.5, .102, "Dots show individual folds. Diamonds show accuracy across all validation predictions.",
             ha="center", fontsize=10, color="#304a65")
    fig.text(.5, .056, "Patient grouping is incomplete. Both designated test partitions remain reserved.",
             ha="center", fontsize=10, color="#304a65")
    fig.savefig(REPORTS / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    plot()
