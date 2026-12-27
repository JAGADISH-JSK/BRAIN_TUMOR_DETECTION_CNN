"""Plot paired changes and the shared error subset separately."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from training.phase7_data import OUT


def plot():
    results = json.loads((OUT / "report.json").read_text())
    rows = results["models"]
    keys = ["control", "crop", "clahe", "resolution", "rad", "phase5", "phase5_plus_rad"]
    labels = ["Control · 224 px", "Border crop", "Local contrast", "Resolution · 320 px",
              "RadImageNet", "Phase 5 ensemble", "Ensemble + RadImageNet"]
    ink, blue, teal = "#193251", "#315fac", "#007568"
    fig = plt.figure(figsize=(12, 6.1), facecolor="white")
    fig.text(.045, .91, "Phase 7   /   MRI classification", color=ink, fontsize=20, weight="bold")
    fig.text(.045, .847, "Five grouped folds    ·    2,919 development slices    ·    594 linked groups",
             color=ink, fontsize=11)
    ax = fig.add_axes([.447, .223, .32, .50])
    yvals = [6.6, 5.6, 4.6, 3.6, 2.6, 1, 0]
    ax.set_ylim(-.45, 7.05)
    ytrans = ax.get_yaxis_transform()
    for x, title in [(-1.25, "Model / input"), (-.16, "Accuracy"), (.5, "Change (percentage points)"),
                     (1.28, "Fixed out of 82")]:
        ax.text(x, 7.62, title, transform=ytrans, weight="bold", color=ink,
                ha="left" if x < -1 else "center", va="center", fontsize=10)
    ax.axvline(0, color=ink, linewidth=1.0)
    ax.axhline(1.8, color="#bccadd", linewidth=1, xmin=-1.25, xmax=1.57, clip_on=False)
    limits = [-1, 1]
    for k, label, y in zip(keys, labels, yvals):
        m = rows[k]
        ref = "phase5" if y < 2 else "control"
        color = ink if k == ref else teal if k in ["rad", "phase5_plus_rad"] else blue
        for x, s in [(-1.25, label), (-.16, f"{m['accuracy']:.2%}"), (1.28, str(m['corrected_82']))]:
            ax.text(x, y, s, transform=ytrans, va="center", ha="left" if x < -1 else "center",
                    fontsize=10.5, color=color, weight="bold" if x > -1 else "normal")
        if k == ref:
            ax.scatter([0], [y], color=ink, s=35, marker="D", zorder=4)
            continue
        delta = m[f"vs_{ref}"]
        a, b = delta["grouped_bootstrap_95_pp"]
        limits.extend([a, b])
        ax.plot([a, b], [y, y], color=color, linewidth=2)
        ax.scatter([delta["accuracy_change_pp"]], [y], color=color, edgecolor="white", s=55, zorder=4)
    ax.set_xlim(np.floor(min(limits)-.08), np.ceil(max(limits)+.08))
    ax.set_yticks([])
    ax.tick_params(colors=ink, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e3eaf0")
    fig.text(.045, .09, "Diamonds mark each section’s baseline. Lines show 95% paired group bootstrap intervals.",
             color=ink, fontsize=10)
    fig.text(.045, .045, "The last column counts correct predictions on the 82 shared glioma–meningioma errors.",
             color=ink, fontsize=10)
    fig.savefig(OUT / "comparison.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
