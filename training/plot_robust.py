"""Compare DenseNet runs using the saved evaluation records only."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from training.shift import BASE, RESULTS


def plot():
    old = json.loads(BASE.read_text())
    new = json.loads((RESULTS / "report.json").read_text())
    old_groups = json.loads((RESULTS / "baseline.json").read_text())["test"]
    rows = [("512_square", "glioma"), ("other", "glioma"),
            ("512_square", "meningioma"), ("other", "meningioma")]
    colors = ["#607694", "#00796b"]
    fig, (ax, chart) = plt.subplots(1, 2, figsize=(12, 5.2), width_ratios=[1.3, 1])
    fig.subplots_adjust(left=.18, right=.97, bottom=.21, top=.74, wspace=.3)
    fig.suptitle("DenseNet121   /   Same 1,187 test slices", y=.97, weight="bold", fontsize=17)
    labels = []
    for group, label in rows:
        size = "512×512" if group == "512_square" else "Other sizes"
        labels.append(f"{label.capitalize()}   ·   {size}\n{old_groups[group][label]['count']} slices")
    for i, (report, groups) in enumerate([(old, old_groups), (new, new["dimensions"])]):
        recall = [groups[g][k]["correct"] / groups[g][k]["count"] for g, k in rows]
        bars = ax.barh(np.arange(4) + (i - .5) * .35, recall, height=.32,
                       color=colors[i], label=f"v{i+1}    {report['test']['accuracy']:.2%} overall accuracy")
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in recall], padding=4, fontsize=9)
        misses = [report["test"]["matrix"][j][2] for j in (0, 1, 3)]
        bars = chart.bar(np.arange(3) + (i - .5) * .36, misses, width=.33, color=colors[i])
        chart.bar_label(bars, padding=3)
    ax.set_yticks(range(4), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.13)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Recall by original image size", weight="bold", pad=12)
    chart.set_xticks(range(3), ["Glioma", "Meningioma", "Pituitary"], fontsize=9)
    chart.set_ylim(0, chart.get_ylim()[1] * 1.12)
    chart.set_title("Tumor slices labeled “no tumor”", weight="bold", pad=12)
    for axis, dim in [(ax, "x"), (chart, "y")]:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis=dim, color="#e1e8ef")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .91), ncol=2, frameon=False)
    fig.text(.5, .06, "The benchmark informed the redesign. Patient independence is unverified.",
             ha="center", color="#475b74", fontsize=10)
    fig.savefig(RESULTS / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
