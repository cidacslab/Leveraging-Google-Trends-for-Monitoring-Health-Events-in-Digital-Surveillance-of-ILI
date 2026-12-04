"""Figure 5: matching of GT and PHC growth signals in four state-category combinations (PNG and PDF)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (save_figure, CATEGORIES, CATEGORY_LABEL, COLOR_GT, COLOR_PHC, CORR, FIG_MAIN, GROWTH, MA_WINDOW,
                    STUDY_END, epi_week, load_phc_state, match_growth_signals, near_phc_event, phc_rate)

PANELS = [("SP", "São Paulo", "diseases"), ("TO", "Tocantins", "diseases"),
          ("TO", "Tocantins", "drugs"), ("PB", "Paraíba", "diseases")]
LAG_COLOR = {-3: "#00441b", -2: "#1b7837", -1: "#5aae61", 0: "#a6dba0", 1: "#fdae61", 2: "#f46d43", 3: "#a50026"}
LAG_LABEL = {-3: "GT 3 wk before", -2: "GT 2 wk before", -1: "GT 1 wk before", 0: "Same week",
             1: "GT 1 wk after", 2: "GT 2 wk after", 3: "GT 3 wk after"}
C_MISSED, C_NEAR, C_FP, C_EVENT = "black", "#9e9e9e", "#6a3d9a", "#fdd0a2"
LW, LW_LINK, ALPHA_LINK, Y_TICKS, TICK_STEP = 1.6, 1.8, 0.85, -0.07, 3


def minmax(s):
    return (s - np.nanmin(s)) / (np.nanmax(s) - np.nanmin(s))


def blocks(sig):
    """(start, end) of each run of consecutive weeks with sig == 1."""
    edges = np.diff(np.r_[0, sig, 0])
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0] - 1))


def line(**kwargs):
    return plt.Line2D([0], [0], **kwargs)


signals = pd.read_csv(GROWTH / "growth_signals_weekly.csv", parse_dates=["date"])
prob = pd.read_csv(GROWTH / "growth_probability.csv", parse_dates=["date"])
phc = load_phc_state()
lag_table = pd.read_csv(CORR / "optimal_lag.csv").set_index(["state", "category"])

fig, axes = plt.subplots(len(PANELS), 1, figsize=(16, 13), sharex=True)
for letter, ax, (state, name, category) in zip("ABCD", axes, PANELS):
    d = signals[(signals["state"] == state) & (signals["category"] == category)]
    d = d.merge(prob, on=["state", "category", "date"], how="left").sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(d["date"])
    gt, event = d["gt_signal"].values, d["phc_event_week"].values
    phc_ma = phc_rate(phc, state)[:STUDY_END].rolling(MA_WINDOW, min_periods=1).mean()
    s_phc, s_gt = minmax(phc_ma.reindex(dates).values), minmax(d["gt_normalized_ma5"].values)
    lags = match_growth_signals(d["phc_event_start"].values, gt)
    missed = [t for t, k in lags.items() if k is None]
    near = near_phc_event(event)

    for a, b in blocks(event):
        ax.axvspan(dates[a] - pd.Timedelta(days=3.5), dates[b] + pd.Timedelta(days=3.5), color=C_EVENT,
                   alpha=0.45, lw=0, zorder=1)
    ax.plot(dates, s_phc, color=COLOR_PHC, lw=LW, zorder=3)
    ax.plot(dates, s_gt, color=COLOR_GT[category], lw=LW, zorder=3)

    for t, k in lags.items():
        if k is not None:
            ax.plot([dates[t + k], dates[t]], [s_gt[t + k], s_phc[t]], color=LAG_COLOR[k], lw=LW_LINK,
                    alpha=ALPHA_LINK, zorder=5)
    for k, color in LAG_COLOR.items():
        ts = np.array([t for t, v in lags.items() if v == k], dtype=int)
        if len(ts):
            ax.scatter(dates[ts], s_phc[ts], marker="o", color=color, s=85, zorder=7, edgecolors="white", lw=1.2)
            ax.scatter(dates[ts + k], s_gt[ts + k], marker="D", color=color, s=45, zorder=7,
                       edgecolors="white", lw=1.0)
    if missed:
        ax.scatter(dates[missed], s_phc[missed], marker="X", color=C_MISSED, s=95, zorder=7,
                   edgecolors="white", lw=1.2)
    for weeks, color in ((np.where((gt == 1) & near)[0], C_NEAR), (np.where((gt == 1) & ~near)[0], C_FP)):
        ax.scatter(dates[weeks], np.full(len(weeks), Y_TICKS), marker="|", s=110, lw=2, color=color, zorder=4)

    r = lag_table.loc[(state, category)]
    ax.set_title(f"{letter}   {name} — {CATEGORY_LABEL[category]}   (CI lower bound = {r['best_low']:.2f} at lag "
                 f"{int(r['best_lag'])}; {'stable' if r['stable'] else 'not stable'})",
                 loc="left", fontsize=11, fontweight="bold")
    ax.set_ylim(Y_TICKS - 0.06, 1.1)
    ax.set_ylabel("Normalized series")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

ticks = dates[::TICK_STEP]
axes[-1].set_xticks(ticks)
axes[-1].set_xticklabels([epi_week(t) for t in ticks], rotation=45, ha="right", fontsize=8)
axes[-1].set_xlim(dates[0] - pd.Timedelta(days=7), dates[-1] + pd.Timedelta(days=7))
axes[-1].set_xlabel("Epidemiological week")

used = [c for c in CATEGORIES if c in {p[2] for p in PANELS}]
handles = [line(color=COLOR_PHC, lw=LW, label="PHC encounters (normalized)")]
handles += [line(color=COLOR_GT[c], lw=LW, label=f"GT search volume, {CATEGORY_LABEL[c]} (normalized)") for c in used]
handles += [
    Patch(facecolor=C_EVENT, alpha=0.45, label="PHC growth event weeks"),
    line(marker="o", color="w", markerfacecolor="#666666", ms=8, label="PHC growth event, first week (colour = lag)"),
    line(marker="D", color="w", markerfacecolor="#666666", ms=7, label="Matched GT signal (colour = lag)"),
    line(color="#666666", lw=LW_LINK, alpha=ALPHA_LINK, label="GT–PHC match")]
handles += [line(marker="s", color="w", markerfacecolor=LAG_COLOR[k], ms=9, label=LAG_LABEL[k])
            for k in sorted(LAG_COLOR)]
handles += [
    line(marker="X", color="w", markerfacecolor=C_MISSED, ms=9, label="PHC growth event without GT signal (missed)"),
    line(marker="|", color=C_NEAR, ms=11, mew=2, lw=0, label="GT growth signal within ±3 wk of a PHC event"),
    line(marker="|", color=C_FP, ms=11, mew=2, lw=0, label="GT growth signal outside PHC events (false positive)")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=4, frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig(FIG_MAIN / "fig5_signal_matching.pdf", bbox_inches="tight")
save_figure(plt.gcf(), FIG_MAIN / "fig5_signal_matching.png", dpi=200)
