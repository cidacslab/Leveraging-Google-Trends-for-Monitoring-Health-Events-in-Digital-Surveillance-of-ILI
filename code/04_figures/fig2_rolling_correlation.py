"""Figure 2: GT and PHC series and rolling correlation (>= 0.50 shaded) in two states."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (CATEGORY_LABEL, COLOR_GT, COLOR_PHC, FIG_MAIN, MA_WINDOW, STABILITY_THRESHOLD,
                    epi_week, gt_category_total, load_gt, load_phc_state, minmax_100, rolling_correlation)

PANELS = [dict(letter="A", state="SP", name="São Paulo", category="diseases", lag=0),
          dict(letter="B", state="RJ", name="Rio de Janeiro", category="drugs", lag=2)]
WINDOW, TICK_STEP = 3, 3

gt, phc = load_gt(), load_phc_state()


def build_panel(state, category, lag, **_):
    g = minmax_100(gt_category_total(gt, category, state))
    start, end = g.index.min(), g.index.max()
    g.index = g.index + pd.Timedelta(weeks=lag)   # GT(t - lag) over PHC(t), PHC on its actual date
    p = phc[phc["state"] == state].set_index("date")
    d = pd.DataFrame({"gt": g, "phc": p["ili_encounters"] / p["population"] * 10000}).dropna().sort_index()
    d["gt"] = minmax_100(d["gt"])
    d = d.rolling(MA_WINDOW, min_periods=1).mean()
    d = d[d.index <= end].copy()                   # keep to the study period
    d["x"] = (d.index - start).days // 7           # position on the x axis (0 = first study week)
    d = d.reset_index(drop=True)
    return d, rolling_correlation(d["gt"], d["phc"], WINDOW), start


data = [build_panel(**p) for p in PANELS]
n_max = max(d["x"].max() for d, _, _ in data) + 1
week_labels = [epi_week(data[0][2] + pd.Timedelta(weeks=i)) for i in range(n_max)]

fig, axes = plt.subplots(len(PANELS), 1, figsize=(22, 7 * len(PANELS)))
fig.subplots_adjust(hspace=0.28)
for i, (ax, p, (d, corr, _)) in enumerate(zip(axes, PANELS, data)):
    last = i == len(PANELS) - 1
    x = d["x"].values
    ax2 = ax.twinx()
    for pos, v in corr.items():
        if v >= STABILITY_THRESHOLD:
            ax.axvspan(x[pos] - 0.5, x[pos] + 0.5, color="gray", alpha=0.25, lw=0, zorder=0)

    ax.plot(x, d["gt"], color=COLOR_GT[p["category"]], lw=2, zorder=3)
    ax.set_ylim(0, 100)
    ax.set_yticks(np.linspace(0, 100, 11))
    ax.set_ylabel("Normalized Search Volumes (%)", fontsize=15, labelpad=8)
    ax.grid(True, linestyle="--", alpha=0.6)

    lo, hi = d["phc"].min(), d["phc"].max()
    ax2.plot(x, d["phc"], color=COLOR_PHC, lw=2)
    ax2.set_ylim(lo, hi)
    ax2.set_yticks(np.linspace(lo, hi, 15))
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.set_ylabel("ILI encounters per 10,000 inhabitants", fontsize=15, labelpad=9)

    ax.set_xlim(-1, n_max + 1)
    ticks = np.arange(0, n_max, TICK_STEP)
    ax.set_xticks(ticks)
    if last:
        ax.set_xticklabels([week_labels[t] for t in ticks], rotation=45, ha="right")
        ax.set_xlabel("Epidemiological Week", fontsize=15, labelpad=9)
    else:
        ax.set_xticklabels([])
    ax.tick_params(axis="both", labelsize=13)
    ax2.tick_params(axis="y", labelsize=13)
    ax.set_title(f"{p['name']} — {CATEGORY_LABEL[p['category']]} category (lag {p['lag']})",
                 loc="left", fontsize=17, pad=10)
    ax.text(-0.045, 1.07, p["letter"], transform=ax.transAxes, fontsize=30, fontweight="bold",
            family="serif", va="bottom", ha="right")
plt.savefig(FIG_MAIN / "fig2_rolling_correlation.png", dpi=300, bbox_inches="tight")
