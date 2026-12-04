"""Figure 4: Brazilian Connectivity Index x 95% CI lower bound of the rolling correlation (optimal lag)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import save_figure, COLOR_REGION, CORR, FIG_MAIN, REGION, REGION_ORDER, STABILITY_THRESHOLD

SIZE, FS, FS_STATE = 70, 12, 9

df = pd.read_csv(CORR / "ibc_vs_stability.csv").sort_values("state").reset_index(drop=True)
df["region"] = df["state"].map(REGION)
rho, p = spearmanr(df["ibc"], df["low"])

fig, ax = plt.subplots(figsize=(8, 6.5))
for r in REGION_ORDER:
    s = df[df["region"] == r]
    ax.scatter(s["ibc"], s["low"], s=SIZE, color=COLOR_REGION[r], label=r, zorder=3, lw=0)

a, b = np.polyfit(df["ibc"], df["low"], 1)   # linear trend, visual reference only
xs = np.array([df["ibc"].min() - 2, df["ibc"].max() + 2])
ax.plot(xs, a * xs + b, ls="--", color="#aaaaaa", lw=1.5, zorder=1)
ax.axhline(STABILITY_THRESHOLD, ls=(0, (0.1, 2.5)), dash_capstyle="round", color="#d62728", lw=2.5, zorder=1)
txt_thr = ax.text(76.3, STABILITY_THRESHOLD + 0.008, f"Stability threshold (LB = {STABILITY_THRESHOLD:.2f})",
                  color="#a0412d", fontsize=FS - 2, ha="right", va="bottom")
txt_rho = ax.text(0.98, 0.03, f"Spearman ρ = {rho:.3f}, p = {p:.3f}", transform=ax.transAxes, ha="right",
                  va="bottom", fontsize=FS - 1, color="#555555")
ax.set_xlabel("Brazilian Connectivity Index (BCI)", fontsize=FS)
ax.set_ylabel("95% CI lower bound of rolling correlation (optimal lag)", fontsize=FS)
ax.tick_params(labelsize=FS - 1)
ax.spines[["top", "right"]].set_visible(False)
handles = [Line2D([], [], marker="o", ls="", markersize=8, color=COLOR_REGION[r], label=r) for r in REGION_ORDER]
leg = ax.legend(handles=handles, title="Region", loc="upper left", frameon=False, fontsize=FS - 2,
                title_fontsize=FS - 2)

# State labels: first position around the point that does not overlap anything
OPTIONS = [(6, 0, "left", "center"), (-6, 0, "right", "center"), (0, 6, "center", "bottom"),
           (0, -6, "center", "top"), (5, 5, "left", "bottom"), (5, -5, "left", "top"),
           (-5, 5, "right", "bottom"), (-5, -5, "right", "top")]
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
radius = np.sqrt(SIZE) / 2 * fig.dpi / 72
pts = ax.transData.transform(df[["ibc", "low"]].to_numpy())
obstacles = [Bbox.from_extents(x - radius, y - radius, x + radius, y + radius) for x, y in pts]
obstacles += [t.get_window_extent(renderer) for t in (txt_thr, txt_rho, leg)]
area = ax.get_window_extent(renderer)


def collides(bb):
    outside = bb.x0 < area.x0 or bb.x1 > area.x1 or bb.y0 < area.y0 or bb.y1 > area.y1
    return outside or any(bb.overlaps(o) for o in obstacles)


def label(row, option):
    dx, dy, ha, va = option
    return ax.annotate(row["state"], (row["ibc"], row["low"]), xytext=(dx, dy), textcoords="offset points",
                       ha=ha, va=va, fontsize=FS_STATE, color="#333333", zorder=4)


for _, row in df.iterrows():
    for option in OPTIONS:
        t = label(row, option)
        if not collides(t.get_window_extent(renderer)):
            break
        t.remove()
    else:
        t = label(row, OPTIONS[0])
    obstacles.append(t.get_window_extent(renderer))
save_figure(plt.gcf(), FIG_MAIN / "fig4_ibc_vs_lower_bound.png")
