"""
Association between the Brazilian Connectivity Index (IBC, 2024) and the CI-LB of each state's optimal
category, after lag optimization and at lag 0 (Spearman). Also builds Table S1.
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CATEGORY_LABEL, CORR, DATA, STABILITY_THRESHOLD, TABLES

lag = pd.read_csv(CORR / "optimal_lag.csv")
ibc = pd.read_csv(DATA / "ibc_state_2024.csv")


def optimal_category(col):
    d = lag.loc[lag.groupby("state")[col].idxmax()]
    return d.set_index("state")


b, b0 = optimal_category("best_low"), optimal_category("lag0_low")
out = ibc.set_index("state").assign(
    category=b["category"], best_lag=b["best_lag"], low=b["best_low"],
    category_lag0=b0["category"], low_lag0=b0["lag0_low"]).reset_index()
out["stable"] = out["low"] >= STABILITY_THRESHOLD
out["stable_lag0"] = out["low_lag0"] >= STABILITY_THRESHOLD
out.to_csv(CORR / "ibc_vs_stability.csv", index=False)

for label, col in (("optimal lag", "low"), ("lag 0", "low_lag0")):
    rho, p = spearmanr(out["ibc"], out[col])
    print(f"Spearman IBC x CI-LB ({label}): rho = {rho:.3f}, p = {p:.3f}, n = {len(out)}")
print("Median IBC:", out.groupby("stable")["ibc"].median().round(1).to_dict())

yes_no = {True: "Yes", False: "No"}
t = out.sort_values("ibc", ascending=False, kind="mergesort")
pd.DataFrame({
    "UF": t["state"], "IBC": t["ibc"].map("{:.2f}".format),
    "Optimal term category": t["category"].map(CATEGORY_LABEL), "Lag": t["best_lag"],
    "LB (95% CI)": t["low"].map("{:.3f}".format), "Stable": t["stable"].map(yes_no),
    "Optimal term category, lag 0": t["category_lag0"].map(CATEGORY_LABEL),
    "LB (95% CI), lag 0": t["low_lag0"].map("{:.3f}".format), "Stable, lag 0": t["stable_lag0"].map(yes_no),
}).to_csv(TABLES / "table_S1_stability_by_state.csv", index=False)
