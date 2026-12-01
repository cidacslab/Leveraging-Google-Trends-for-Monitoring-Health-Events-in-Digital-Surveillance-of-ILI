"""Figure S3: timing of the GT growth signals matched to PHC growth events, by state (A-C: categories)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CATEGORIES, FIG_SUPP, GROWTH

LABELS = {"before_3wk": "GT 3 wk before", "before_2wk": "GT 2 wk before", "before_1wk": "GT 1 wk before",
          "same_week": "Same week", "after_1wk": "GT 1 wk after", "after_2wk": "GT 2 wk after",
          "after_3wk": "GT 3 wk after", "missed": "Missed"}
COLORS = ["#084594", "#2171b5", "#4292c6", "#9ecae1", "#fd8d3c", "#d94801", "#7f2704", "#d9d9d9"]
DARK = {"GT 3 wk before", "GT 2 wk before", "GT 2 wk after", "GT 3 wk after"}
X_TOTAL = 103

plt.rcParams.update({"font.family": "sans-serif", "axes.labelsize": 12})
df = pd.read_csv(GROWTH / "signal_matching_by_state.csv")
for part, c in zip("ABC", CATEGORIES):
    d = df[df["category"] == c].set_index("state").sort_index()
    pct = (d[list(LABELS)].div(d["events"], axis=0) * 100).rename(columns=LABELS)
    pct = pct.sort_values("Missed", kind="mergesort")   # decreasing sensitivity, ties in alphabetical order
    totals = d["events"].loc[pct.index]

    fig, ax = plt.subplots(figsize=(10, 10))
    pct.plot(kind="barh", stacked=True, color=COLORS, ax=ax, width=0.7)
    ax.set_xlabel("Percentage of PHC growth events (%)")
    ax.set_ylabel("State")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.legend(bbox_to_anchor=(1.12, 1), loc="upper left", frameon=False, title="Matched GT growth signal")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for n in range(len(pct)):
        cum = 0
        for col in pct.columns:
            w = pct.iloc[n][col]
            if w > 4:
                ax.text(cum + w / 2, n, f"{w:.0f}%", ha="center", va="center", fontsize=8, fontweight="bold",
                        color="white" if col in DARK else "black")
            cum += w
        ax.text(X_TOTAL, n, f"{totals.iloc[n]:.0f}", ha="center", va="center", fontsize=9, color="#333333",
                clip_on=False)
    ax.text(X_TOTAL, -0.75, "Total\n(n)", ha="center", va="bottom", fontsize=9, fontweight="bold",
            color="#333333", clip_on=False)
    plt.tight_layout()
    plt.savefig(FIG_SUPP / f"figS3{part}_signal_timing_{c}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
