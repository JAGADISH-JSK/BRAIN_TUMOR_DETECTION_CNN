"""Render the Phase 6 comparison using only the aggregate reports."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from training.phase6_data import OUT


def plot():
    audit = json.loads((OUT / "errors.json").read_text())
    report = json.loads((OUT / "report.json").read_text())
    rows = report["models"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 5.6), width_ratios=[1.05, 1])
    fig.subplots_adjust(left=.123, right=.97, bottom=.25, top=.73, wspace=.52)
    fig.suptitle("Phase 6   /   High-resolution MRI classification", fontsize=17,
                 weight="bold", y=.96)
    fig.text(.5, .845, "Five grouped validation folds   ·   2,919 slices   ·   594 linked groups",
             ha="center", color="#395775")
    matrix = np.array(audit["matrix"])
    labels = ["Glioma", "Meningioma", "No tumor", "Pituitary"]
    left.imshow(matrix, cmap="Blues", aspect="auto")
    left.set_yticks(range(4), labels)
    left.set_xticks(range(4), labels, fontsize=9)
    left.set_ylabel("Dataset label")
    left.set_xlabel("Phase 5 ensemble prediction", labelpad=9)
    for (i, j), value in np.ndenumerate(matrix):
        left.text(j, i, str(value) if i != j else "–", ha="center", va="center",
                  weight="bold", color="white" if value > 30 else "#123758")
    left.set_title("141 errors shared by all three models", weight="bold", pad=15)
    keys = ["eff224", "eff320", "phase5", "replace_eff", "equal_four"]
    names = ["EfficientNetV2 · 224", "EfficientNetV2 · 320", "Phase 5 ensemble",
             "Replace 224 with 320", "All four models"]
    for i, key in enumerate(keys):
        row = rows[key]
        color = {"phase5": "#374861", "equal_four": "#007669"}.get(key, "#4b74b4")
        right.scatter(row["fold_accuracy"], [i]*5, s=32, color=color, alpha=.45, zorder=2)
        right.scatter(row["accuracy"], i, marker="D", color=color, edgecolors="white", s=90, zorder=3)
        right.text(1, i, f"{row['accuracy']:.2%}", color=color, weight="bold", ha="right",
                   va="center", transform=right.get_yaxis_transform())
    lo, hi = right.get_xlim()
    right.set_xlim(lo, hi + .27 * (hi-lo))
    right.set_yticks(range(len(names)), names)
    right.tick_params(axis="y", length=0)
    right.spines[["top", "left", "right"]].set_visible(False)
    right.set_ylim(4.6, -.6)
    right.grid(axis="y", color="#dbebf1")
    right.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set_title("Grouped validation accuracy", weight="bold", pad=15)
    right.set_xlabel("Dots show folds. Diamonds show pooled accuracy.", labelpad=9, fontsize=9)
    delta = rows["equal_four"]["vs_phase5"]
    fig.text(.5, .065, f"Four-model average vs. Phase 5   ·   {delta['corrected']} errors corrected"
             f"   ·   {delta['regressed']} new errors   ·   {rows['equal_four']['recovered_shared']} of 141 shared errors corrected",
             ha="center", color="#213d57", weight="bold")
    fig.savefig(OUT / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    plot()
