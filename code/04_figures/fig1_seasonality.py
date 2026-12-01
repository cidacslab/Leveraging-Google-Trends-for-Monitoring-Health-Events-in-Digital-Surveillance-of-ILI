"""Figure 1: national GT (normalized, 5-week moving average) and PHC series."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (CATEGORIES, CATEGORY_LABEL, COLOR_GT, COLOR_PHC, FIG_MAIN, MA_WINDOW, epi_week,
                    gt_category_total, load_gt, load_phc_national, minmax_100)

FS_LABEL, FS_TICK = 24, 18

gt = load_gt()
phc = load_phc_national().set_index("date")["ili_encounters"].rolling(MA_WINDOW, min_periods=1).mean()
weeks = [epi_week(t) for t in phc.index]

fig = plt.figure(figsize=(20, 5))
ax1 = fig.add_subplot()
ax2 = ax1.twinx()
for c in CATEGORIES:
    s = minmax_100(gt_category_total(gt, c)).rolling(MA_WINDOW, min_periods=1).mean()
    ax1.plot([epi_week(t) for t in s.index], s.values, label=CATEGORY_LABEL[c], lw=2, color=COLOR_GT[c])

ax2.plot(weeks, phc.values, color=COLOR_PHC, linewidth=2)
ax2.set_ylim(phc.min(), phc.max())
ax2.set_yticks(np.linspace(phc.min(), phc.max(), 6))
ax2.tick_params(axis="y", labelsize=FS_TICK)
ax2.set_ylabel("ILI PHC encounters", fontsize=FS_LABEL, labelpad=15)

ax1.set_ylim(0, 100)
ax1.set_xlabel("Epidemiological Week", fontsize=FS_LABEL, labelpad=15)
ax1.set_ylabel("Normalized Search\nVolumes (%)", fontsize=FS_LABEL, labelpad=15)
ax1.grid(alpha=0.3)
ax1.set_xlim(weeks[0], weeks[-1])
ax1.set_xticks(weeks[::5])
ax1.tick_params(axis="x", rotation=45, labelsize=FS_TICK)
ax1.tick_params(axis="y", labelsize=FS_TICK)
fig.subplots_adjust(left=0.06, right=0.94, bottom=0.2)
plt.savefig(FIG_MAIN / "fig1_seasonality.png", dpi=300, bbox_inches="tight")
