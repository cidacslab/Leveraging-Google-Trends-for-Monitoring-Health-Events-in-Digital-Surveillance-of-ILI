"""
Median rolling correlation and 95% CI by moving block bootstrap (1,500 resamples, 6-week blocks).

The blocks are resampled from the series of weekly rolling correlation coefficients; each resample
is summarized by its median, and the CI is given by the 2.5th and 97.5th percentiles.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CORR

B, BLOCK, SEED = 1500, 6, 42


def mbb_ci_median(x, n_boot=B, block=BLOCK):
    rng = np.random.default_rng(SEED)
    x = np.asarray(x, float)
    n = len(x)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, max(1, n - block + 1), size=(n_boot, k))
    medians = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts[b]])[:n]
        medians[b] = np.median(x[idx])
    return np.quantile(medians, [0.025, 0.975])


weekly = pd.read_csv(CORR / "rolling_correlation_weekly.csv")
rows = []
for (category, state, lag), s in weekly.groupby(["category", "state", "lag"])["corr"]:
    s = s.dropna()
    low, high = mbb_ci_median(s)
    rows.append((category, state, lag, np.median(s), low, high))
out = pd.DataFrame(rows, columns=["category", "state", "lag", "median", "low", "high"])
out.to_csv(CORR / "bootstrap_ci.csv", index=False)
print("Saved: bootstrap_ci.csv", out.shape)
