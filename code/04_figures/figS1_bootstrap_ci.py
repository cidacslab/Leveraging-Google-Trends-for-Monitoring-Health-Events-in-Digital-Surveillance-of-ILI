"""Figure S1: median rolling correlation and 95% bootstrap CI by state, lag and term category."""
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CATEGORIES, CATEGORY_LABEL, CORR, FIG_SUPP, STABILITY_THRESHOLD

LAGS = [0, 1, 2, 3]
COLORS = {0: "#d7191c", 1: "#fdae61", 2: "#2c7bb6", 3: "#946FC9"}
MARKERS = {0: "o", 1: "s", 2: "D", 3: "^"}
OFFSETS = {0: -1.2, 1: -0.4, 2: 0.4, 3: 1.2}
STEP = 4.0

ci = pd.read_csv(CORR / "bootstrap_ci.csv")
# States ordered by the CI lower bound at the optimal lag for Diseases
order = list(ci[ci["category"] == "diseases"].groupby("state")["low"].max().sort_values(ascending=False).index)
y_pos = np.arange(len(order)) * STEP

fig, axes = plt.subplots(1, 3, figsize=(15, 16), sharey=True)
for j, (ax, c) in enumerate(zip(axes, CATEGORIES)):
    for y in y_pos[::2]:
        ax.axhspan(y - STEP / 2, y + STEP / 2, facecolor="#c8c8c8", edgecolor="none", alpha=0.7, zorder=0)
    for lag in LAGS:
        d = ci[(ci["category"] == c) & (ci["lag"] == lag)].set_index("state").reindex(order)
        x, low, high = d["median"].to_numpy(), d["low"].to_numpy(), d["high"].to_numpy()
        ax.errorbar(x, y_pos + OFFSETS[lag], xerr=[x - low, high - x], fmt=MARKERS[lag], color=COLORS[lag],
                    ecolor=COLORS[lag], capsize=3, elinewidth=2, markersize=6, zorder=3)
    ax.axvline(0, color="black", lw=1, alpha=0.5, zorder=2)
    ax.axvline(STABILITY_THRESHOLD, color="red", linestyle="--", lw=2.0, alpha=0.85, zorder=4)
    for y in y_pos[:-1]:
        ax.axhline(y + STEP / 2, color="white", linestyle="-", lw=1.5, zorder=1)
    ax.grid(axis="x", linestyle="--", alpha=0.3, zorder=1)
    ax.set_xlim(-0.05, 1.0)
    ax.set_ylim(max(y_pos) + STEP, -STEP)
    ax.set_xlabel(f"{CATEGORY_LABEL[c]} (GT × PHC)", fontsize=13, fontweight="bold")
    ax.set_xticks([0, 0.5, 1.0])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if j == 0:
        ax.set_yticks(y_pos)
        ax.set_yticklabels(order, fontsize=12)
        ax.set_ylabel("States", fontsize=14)
    else:
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)

handles = [mlines.Line2D([], [], color=COLORS[k], marker=MARKERS[k], lw=2, markersize=8, label=f"Lag {k} wk")
           for k in LAGS]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=12, frameon=False)
plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig(FIG_SUPP / "figS1_bootstrap_ci.png", dpi=300, bbox_inches="tight")
