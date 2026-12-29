"""Plot the frozen versus fine-tuned validation comparison."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from training.final_data import OUT
from training.region_plan import BACKBONES

INK, TEAL, BLUE = "#193251", "#007566", "#4169ab"


def plot():
    report = json.loads((OUT / "report.json").read_text())
    data = report["models"]
    names = ["DenseNet121", "EfficientNetV2-B0", "ConvNeXt-Tiny", "320 px ensemble", "224 + 320 px"]
    pairs = [(data[f"{key}_frozen"], data[f"{key}_tuned"]) for key in BACKBONES]
    pairs += [(data["frozen320"], data["tuned320"]),
              (data["multiscale_frozen"], data["multiscale_tuned"])]
    baseline = data["prior224"]["accuracy"]*100
    fig = plt.figure(figsize=(13.2, 6.4), facecolor="white")
    fig.text(.046, .92, "Higher-resolution attention and backbone fine-tuning", size=19, weight="bold", color=INK)
    fig.text(.046, .852, "2,919 slices   ·   594 linked groups   ·   Five validation folds   ·   10 × 10 attention grid",
             color=INK, size=11)
    ax = fig.add_axes([.235, .236, .37, .485])
    acc = np.array([[r["accuracy"]*100 for r in pair] for pair in pairs])
    low = np.floor(min(acc.min(), baseline)-.3)
    high = np.ceil(max(acc.max(), 95)+.3)
    ax.set_xlim(low, high)
    ax.set_ylim(-.5, 4.5)
    ax.axvline(baseline, linestyle=":", color=INK)
    ax.axvline(95, linestyle="--", color="#aa5535")
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(low, high+.1, 1))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.tick_params(colors=INK)
    ax.grid(axis="x", color="#d9e5ed", alpha=.7)
    ax.set_axisbelow(True)
    for x, name, color in [(.046, "Model", INK), (.235, "Grouped validation accuracy", INK),
                           (.675, "Frozen", BLUE), (.775, "Tuned", TEAL), (.902, "Net change", INK)]:
        fig.text(x, .766, name, color=color, weight="bold", ha="left" if x < .6 else "center", size=11)
    for i, (label, pair) in enumerate(zip(names, pairs)):
        y = 4-i
        a, b = acc[i]
        ax.plot([a, b], [y+.095, y-.095], color="#95aec1", lw=2.5, zorder=2)
        ax.scatter(a, y+.095, c=BLUE, edgecolor="white", s=90, zorder=3)
        ax.scatter(b, y-.095, c=TEAL, edgecolor="white", marker="D", s=74, zorder=4)
        line = .236+.485*(y+.5)/5
        delta = pair[1]["correct"] - pair[0]["correct"]
        fig.text(.046, line, label, color=INK, va="center", size=11, weight="bold" if i == 3 else "normal")
        for x, val, c in [(.675, f"{a:.2f}%", BLUE), (.775, f"{b:.2f}%", TEAL), (.902, f"{delta:+d} slices", INK)]:
            fig.text(x, line, val, color=c, va="center", ha="center", size=11, weight="bold")
    fig.text(.046, .105, f"Blue circles show the frozen backbone. Green diamonds show fine-tuning. The dotted line marks the prior {baseline:.2f}% result.",
             size=10, color=INK)
    fig.text(.046, .055, "The dashed line marks 95%. Net change counts the additional correct predictions after fine-tuning at the same resolution.",
             size=10, color=INK)
    fig.savefig(OUT / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
