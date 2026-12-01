"""Optimal lag (0-3 weeks) of each state-category combination: highest 95% CI lower bound (CI-LB)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CATEGORIES, CORR, STABILITY_THRESHOLD

ci = pd.read_csv(CORR / "bootstrap_ci.csv").sort_values(["state", "category", "lag"])
key = ["state", "category"]
lag0 = ci[ci["lag"] == 0].set_index(key)[["median", "low", "high"]].add_prefix("lag0_")
best = ci.loc[ci.groupby(key)["low"].idxmax()].set_index(key)
best = best.rename(columns={"lag": "best_lag", "median": "best_median", "low": "best_low", "high": "best_high"})
out = lag0.join(best).round(4)
out["stable_lag0"] = out["lag0_low"] >= STABILITY_THRESHOLD
out["stable"] = out["best_low"] >= STABILITY_THRESHOLD
out = out.reset_index()
out.to_csv(CORR / "optimal_lag.csv", index=False)

stable = out[out["stable"]]
print(f"Stable combinations: {len(stable)}/{len(out)} (already stable at lag 0: {out['stable_lag0'].sum()})")
for c in CATEGORIES:
    s = stable[stable["category"] == c]
    print(f"  {c:9s} {len(s):2d} states ({s['stable_lag0'].sum()} at lag 0): {', '.join(s['state'])}")
print("States with a stable association in at least one category:",
      f"{stable['state'].nunique()} (lag 0: {out[out['stable_lag0']]['state'].nunique()})")
print("Optimal lags of the stable combinations:", stable["best_lag"].value_counts().sort_index().to_dict())
