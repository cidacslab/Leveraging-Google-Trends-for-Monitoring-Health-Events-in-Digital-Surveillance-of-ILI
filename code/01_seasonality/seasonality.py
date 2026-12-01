"""
National overview: descriptive statistics of the PHC series and Friedman test for seasonality
(calendar years 2023 and 2024 as blocks, epidemiological weeks as repeated measures).
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import friedmanchisquare

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (CATEGORIES, CATEGORY_LABEL, MA_WINDOW, TABLES, epi_week, gt_category_total,
                    load_gt, load_phc_national, minmax_100)

phc = load_phc_national().set_index("date")["ili_encounters"]
weeks = phc.index.map(epi_week)

print(f"ILI-related PHC encounters: {phc.sum():,}")
print(f"Weekly median (IQR): {phc.median():,.0f} ({phc.quantile(.25):,.0f}-{phc.quantile(.75):,.0f})")
for year in ("2023", "2024", "2025"):
    s = phc[weeks.str.startswith(year)]
    print(f"Peak {year}: EW {epi_week(s.idxmax())} ({s.max():,} encounters)")


def friedman(series):
    d = pd.DataFrame({"value": series.values, "year": [epi_week(t)[:4] for t in series.index],
                      "week": [epi_week(t)[5:] for t in series.index]})
    d = d[d["year"].isin(["2023", "2024"])]   # complete years only
    table = d.pivot(index="year", columns="week", values="value").dropna(axis=1)
    return (*friedmanchisquare(*[table[c] for c in table.columns]), table.shape[1])


def moving_average(s):
    return s.rolling(MA_WINDOW, min_periods=1).mean()


gt = load_gt()
series = {"PHC encounters": moving_average(phc)}
for c in CATEGORIES:
    series[f"GT - {CATEGORY_LABEL[c]}"] = moving_average(minmax_100(gt_category_total(gt, c)))

rows = [(name, *friedman(s)) for name, s in series.items()]
out = pd.DataFrame(rows, columns=["series", "chi2", "p_value", "weeks"])
out.to_csv(TABLES / "friedman_seasonality.csv", index=False)
print("\nFriedman test (5-week moving averages, 2023-2024)")
print(out.round({"chi2": 2, "p_value": 6}).to_string(index=False))
