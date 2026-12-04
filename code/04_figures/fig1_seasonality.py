"""Figure 1: national GT (normalized, lines) and PHC encounters (bars), 5-week moving averages."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (save_figure, CATEGORIES, CATEGORY_LABEL, COLOR_GT, FIG_MAIN, MA_WINDOW, epi_week,
                    gt_category_total, load_gt, load_phc_national, minmax_100)

FS_LABEL, FS_TICK = 24, 18
COLOR_PHC_BAR = "#c8c8c8"

gt = load_gt()
phc = load_phc_national().set_index("date")["ili_encounters"].rolling(MA_WINDOW, min_periods=1).mean()
weeks = [epi_week(t) for t in phc.index]

fig = plt.figure(figsize=(20, 8))
ax1 = fig.add_subplot()
ax2 = ax1.twinx()

# PHC encounters as bars on the right axis, behind the GT lines
ax2.bar(weeks, phc.values, width=0.85, color=COLOR_PHC_BAR, label="PHC encounters", zorder=1)
ax2.set_ylim(0, 750000)
ax2.set_yticks(np.arange(0, 750001, 150000))
ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:,.0f}"))
ax2.tick_params(axis="y", labelsize=FS_TICK)
ax2.set_ylabel("ILI-related PHC encounters (n)", fontsize=FS_LABEL, labelpad=15)

# GT categories as lines on the left axis
ax1.set_zorder(ax2.get_zorder() + 1)
ax1.patch.set_visible(False)
for c in CATEGORIES:
    s = minmax_100(gt_category_total(gt, c)).rolling(MA_WINDOW, min_periods=1).mean()
    ax1.plot([epi_week(t) for t in s.index], s.values, label=CATEGORY_LABEL[c], lw=2.5, color=COLOR_GT[c])

ax1.set_ylim(0, 100)
ax1.set_xlabel("Epidemiological Week", fontsize=FS_LABEL, labelpad=15)
ax1.set_ylabel("Normalized Search Volumes (%)", fontsize=FS_LABEL, labelpad=15)
ax1.grid(alpha=0.3)
ax1.set_xlim(-0.5, len(weeks) - 0.5)
# ticks every 13 weeks (W01, W14, W27, W40), labelled as 2023-W01
pos_ticks = [i for i, w in enumerate(weeks) if int(w[-2:]) in (1, 14, 27, 40)]
ax1.set_xticks(pos_ticks)
ax1.set_xticklabels([weeks[i][:4] + "-W" + weeks[i][-2:] for i in pos_ticks])
ax1.tick_params(axis="x", labelsize=FS_TICK)
ax1.tick_params(axis="y", labelsize=FS_TICK)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, ncol=4, frameon=False, fontsize=FS_TICK,
           loc="lower center", bbox_to_anchor=(0.5, 1.0))

fig.subplots_adjust(left=0.06, right=0.94, bottom=0.2)
save_figure(fig, FIG_MAIN / "fig1_seasonality.png")
