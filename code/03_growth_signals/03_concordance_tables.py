"""
Concordance between GT and PHC growth signals: Table 2 and Tables S2-S4, and the comparison between
combinations with and without a stable correlation.

Statistics reported in the text:
- odds ratio of a PHC growth event being captured (stable vs not): logistic GEE on events, exchangeable
  working correlation within state, robust 95% CI;
- permutation test: difference in sensitivity, permuting the stability classification between states (the
  three categories of a state are kept together), two-sided;
- difference in PPV (percentage points): Gaussian GEE on the 81 combinations, adjusted for term category,
  exchangeable working correlation within state, robust 95% CI;
- Spearman correlation of the concordance metrics with the CI-LB at the optimal lag (81 combinations).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import fisher_exact, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CATEGORIES, CATEGORY_LABEL, CORR, GROWTH, TABLES

N_PERM, SEED = 100_000, 42

d = pd.read_csv(GROWTH / "signal_matching_by_state.csv")
lag = pd.read_csv(CORR / "optimal_lag.csv")[["state", "category", "best_lag", "best_low", "stable"]]
d = d.merge(lag, on=["state", "category"], validate="one_to_one")
LAG_COLS = ["before_3wk", "before_2wk", "before_1wk", "same_week", "after_1wk", "after_2wk", "after_3wk"]
COUNTS = ["events", *LAG_COLS, "missed", "TP", "FN", "TP1", "FP1", "FN1", "TN1"]


def add_metrics(x):
    return x.assign(sens=100 * x.TP / (x.TP + x.FN), spec=100 * x.TN1 / (x.TN1 + x.FP1),
                    ppv=100 * x.TP1 / (x.TP1 + x.FP1), npv=100 * x.TN1 / (x.TN1 + x.FN1))


def pct(x):
    return f"{x:.1f}%"


def n_pct(k, total):
    return [f"{int(a)} ({100 * a / t:.1f}%)" for a, t in zip(k, total)]


def concordance_table(x):
    return pd.DataFrame({
        "Total": x.events,
        "Before (1-3 wk)": n_pct(x.before_3wk + x.before_2wk + x.before_1wk, x.events),
        "Same week": n_pct(x.same_week, x.events), "After 1 wk": n_pct(x.after_1wk, x.events),
        "After 2 wk": n_pct(x.after_2wk, x.events), "After 3 wk": n_pct(x.after_3wk, x.events),
        "Missed": n_pct(x.missed, x.events), "Sens.": x.sens.map(pct), "Spec.": x.spec.map(pct),
        "PPV": x.ppv.map(pct), "NPV": x.npv.map(pct)})


d = add_metrics(d)
d.to_csv(GROWTH / "concordance_metrics.csv", index=False)

# Table 2: by stability
g = d.groupby("stable")[COUNTS].sum().sort_index(ascending=False)
g = add_metrics(g.assign(combinations=d.groupby("stable").size()))
pd.DataFrame({"Correlation": ["Stable", "Unstable"], "State-category combinations": g.combinations.values,
              "PHC growth events": g.events.values, "Captured": g.TP.values, "Sens.": g.sens.map(pct).values,
              "Missed": (100 - g.sens).map(pct).values, "Spec.": g.spec.map(pct).values,
              "PPV": g.ppv.map(pct).values, "NPV": g.npv.map(pct).values
              }).to_csv(TABLES / "table_2_concordance_by_stability.csv", index=False)

# Table S2: by category
s2 = add_metrics(d.groupby("category")[COUNTS].sum().loc[CATEGORIES])
t = concordance_table(s2)
t.insert(0, "Category", [CATEGORY_LABEL[c] for c in s2.index])
t.to_csv(TABLES / "table_S2_concordance_by_category.csv", index=False)

# Table S3: by state and category
for part, c in zip("abc", CATEGORIES):
    x = d[d.category == c].sort_values("state")
    t = concordance_table(x)
    t.insert(0, "State", x.state)
    t["Stable correlation (Fig. 3)"] = x.stable.map({True: "Yes", False: "No"})
    t.to_csv(TABLES / f"table_S3{part}_concordance_{c}.csv", index=False)

# Table S4: capture of PHC growth events by stability and category (Wald CI, Fisher's exact test)
rows = []
for c in ["diseases", "drugs", "symptoms", "all"]:
    x = d if c == "all" else d[d.category == c]
    a, b = x[x.stable], x[~x.stable]
    tp, fn, tp0, fn0 = a.TP.sum(), a.FN.sum(), b.TP.sum(), b.FN.sum()
    or_, se = tp * fn0 / (fn * tp0), np.sqrt(1 / tp + 1 / fn + 1 / tp0 + 1 / fn0)
    rows.append([
        CATEGORY_LABEL.get(c, "All categories"), f"{len(a)} / {len(b)}",
        f"{tp}/{tp + fn} ({100 * tp / (tp + fn):.1f}%)", f"{tp0}/{tp0 + fn0} ({100 * tp0 / (tp0 + fn0):.1f}%)",
        f"{100 * fn / (tp + fn):.1f}% vs {100 * fn0 / (tp0 + fn0):.1f}%",
        f"{or_:.2f} ({or_ * np.exp(-1.96 * se):.2f}-{or_ * np.exp(1.96 * se):.2f})",
        f"{fisher_exact([[tp, fn], [tp0, fn0]])[1]:.3f}", f"{a.ppv.median():.1f}% vs {b.ppv.median():.1f}%"])
pd.DataFrame(rows, columns=["Term category", "Combinations (stable / unstable)", "Events captured, stable",
                            "Events captured, unstable", "Missed events (stable vs unstable)",
                            "Odds ratio (95% CI)", "Fisher exact p", "Median PPV (stable vs unstable)"]
             ).to_csv(TABLES / "table_S4_capture_by_stability_and_category.csv", index=False)

# Stable vs not stable
state_id = pd.factorize(d.state)[0]
X = sm.add_constant(d[["stable"]].astype(float))
ev = np.repeat(np.arange(len(d)), d.events)
y = np.concatenate([[1] * a + [0] * b for a, b in zip(d.TP, d.FN)])
odds = sm.GEE(y, X.iloc[ev].reset_index(drop=True), groups=state_id[ev], family=sm.families.Binomial(),
              cov_struct=sm.cov_struct.Exchangeable()).fit()
lo, hi = np.exp(odds.conf_int().loc["stable"])

# Interaction stability x category, same GEE (smallest p-value of the interaction terms)
Xi = pd.get_dummies(d.category, drop_first=True).astype(float)
Xi = X.join(Xi).join(Xi.mul(d.stable.astype(float), axis=0).add_prefix("stable:"))
inter = sm.GEE(y, Xi.iloc[ev].reset_index(drop=True), groups=state_id[ev], family=sm.families.Binomial(),
               cov_struct=sm.cov_struct.Exchangeable()).fit()
p_inter = inter.pvalues[[c for c in Xi if c.startswith("stable:")]].min()

Xc = X.join(pd.get_dummies(d.category, drop_first=True).astype(float))
ppv = sm.GEE(d.ppv, Xc, groups=state_id, cov_struct=sm.cov_struct.Exchangeable()).fit()
plo, phi = ppv.conf_int().loc["stable"]

wide = {k: d.pivot(index="state", columns="category", values=k).values for k in ("stable", "TP", "events")}
S = wide["stable"].astype(bool)


def sens_difference(m):
    return wide["TP"][m].sum() / wide["events"][m].sum() - wide["TP"][~m].sum() / wide["events"][~m].sum()


rng = np.random.default_rng(SEED)
obs = sens_difference(S)
perm = np.array([sens_difference(S[rng.permutation(len(S))]) for _ in range(N_PERM)])
p_perm = (1 + (np.abs(perm) >= abs(obs)).sum()) / (N_PERM + 1)

res = [("Odds ratio of capture (stable vs not)", np.exp(odds.params["stable"]), lo, hi, odds.pvalues["stable"]),
       ("Difference in sensitivity (pp), state-level permutation", 100 * obs, np.nan, np.nan, p_perm),
       ("Difference in PPV (pp), adjusted for category", ppv.params["stable"], plo, phi, ppv.pvalues["stable"])]
res.append(("Interaction stability x category (smallest p)", np.nan, np.nan, np.nan, p_inter))
for m in ("sens", "spec", "ppv", "npv"):
    rho, p = spearmanr(d["best_low"], d[m])
    res.append((f"Spearman {m} x CI-LB (n = {len(d)})", rho, np.nan, np.nan, p))
res = pd.DataFrame(res, columns=["statistic", "estimate", "ci_low", "ci_high", "p_value"])
res.to_csv(TABLES / "stability_comparison_statistics.csv", index=False)
print(res.round(4).to_string(index=False))
