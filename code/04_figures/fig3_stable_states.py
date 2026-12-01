"""Figure 3: states with a stable association, by term category."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (CATEGORIES, CATEGORY_LABEL, COLOR_GT, COLOR_REGION, CORR, FIG_MAIN, REGION, REGION_ORDER)

X_SQUARE, X_LABEL, X_FIRST, DX, BAR = 0.0, 0.22, 1.25, 1.25, 1.0
FS, C_EMPTY, C_TEXT, C_LINE, C_NONE = 12, "#efece4", "#444444", "#dddddd", "#d0d0d0"

tab = pd.read_csv(CORR / "optimal_lag.csv").pivot(index="state", columns="category", values="stable")[CATEGORIES]
tab["region"] = tab.index.map(REGION)


def block(row):
    """Row order: stable in all categories, then in Diseases, Symptoms, Drugs, then in none."""
    if row[CATEGORIES].all():
        return 0
    return next((k for k, c in enumerate(CATEGORIES, start=1) if row[c]), 4)


tab["block"] = tab.apply(block, axis=1)
tab["region_order"] = tab["region"].map(REGION_ORDER.index)
tab = tab.reset_index().sort_values(["block", "region_order", "state"]).reset_index(drop=True)

n = len(tab)
xs = [X_FIRST + i * DX for i in range(len(CATEGORIES))]
x_max = xs[-1] + BAR / 2 + 0.12
fig, ax = plt.subplots(figsize=(7.5, 9.5))
ax.set_xlim(X_SQUARE - 0.15, x_max + 0.1)
ax.set_ylim(n - 0.5, -1.4)
ax.axis("off")
ax.text(X_LABEL, -1, "State", ha="left", va="center", fontsize=FS + 2, color=C_TEXT)
for x, c in zip(xs, CATEGORIES):
    ax.text(x, -1, CATEGORY_LABEL[c], ha="center", va="center", fontsize=FS + 2, color=C_TEXT)
ax.plot([X_SQUARE - 0.1, x_max], [-0.5, -0.5], color="#999999", lw=1)

for y, row in tab.iterrows():
    ax.scatter(X_SQUARE, y, marker="s", s=110, color=COLOR_REGION[row["region"]], lw=0)
    if not row[CATEGORIES].any():
        x_end = X_FIRST - BAR / 2 - 0.1
        ax.add_patch(Rectangle((X_SQUARE - 0.1, y - 0.5), x_end - (X_SQUARE - 0.1), 1,
                               facecolor=C_NONE, lw=0, zorder=0))
    ax.text(X_LABEL, y, row["state"], ha="left", va="center", fontsize=FS, color="#222222", zorder=2)
    for x, c in zip(xs, CATEGORIES):
        ax.plot([x - BAR / 2, x + BAR / 2], [y, y], color=COLOR_GT[c] if row[c] else C_EMPTY,
                lw=11, solid_capstyle="round")
    ax.plot([X_SQUARE - 0.1, x_max], [y + 0.5, y + 0.5], color=C_LINE, lw=0.6)

handles = [Line2D([], [], marker="s", ls="", markersize=11, color=COLOR_REGION[r], label=r) for r in REGION_ORDER]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.1), ncol=len(handles), frameon=False,
           fontsize=FS - 1, handletextpad=0.4, columnspacing=1.4, labelcolor=C_TEXT)
plt.savefig(FIG_MAIN / "fig3_stable_states.png", dpi=300, bbox_inches="tight")
