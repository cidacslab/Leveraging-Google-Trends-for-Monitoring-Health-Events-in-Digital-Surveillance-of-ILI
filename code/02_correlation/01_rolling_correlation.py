"""
Rolling Pearson correlation (3-week window, 1-week step) between the 5-week moving averages of GT
and PHC series, for 27 states x 3 categories x lags 0-3 (GT at week t-k paired with PHC at week t).

The `date` column is the centre of the window in the GT calendar (week t-k).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (CATEGORIES, CORR, MA_WINDOW, STATES, gt_category_total, load_gt,
                    load_phc_state, minmax_100, rolling_correlation)

WINDOW = 3
LAGS = [0, 1, 2, 3]

gt, phc = load_gt(), load_phc_state()
parts = []
for state in STATES:
    p = phc[phc["state"] == state].set_index("date")
    rate = (p["ili_encounters"] / p["population"] * 10000).rename("y")
    for category in CATEGORIES:
        g = minmax_100(gt_category_total(gt, category, state)).rename("x")
        d = pd.concat([g, rate], axis=1, join="inner").sort_index()
        x = minmax_100(d["x"].rolling(MA_WINDOW).mean()).dropna()
        y = minmax_100(d["y"].rolling(MA_WINDOW).mean()).dropna()
        for lag in LAGS:
            m = pd.concat([x, y.shift(-lag)], axis=1).dropna()
            r = rolling_correlation(m["x"], m["y"], WINDOW)
            parts.append(pd.DataFrame({"date": r.index, "state": state, "category": category,
                                       "lag": lag, "corr": r.values}))
    print(state, end=" ", flush=True)

out = pd.concat(parts, ignore_index=True)
out.to_csv(CORR / "rolling_correlation_weekly.csv", index=False)
print("\nSaved: rolling_correlation_weekly.csv", out.shape)
