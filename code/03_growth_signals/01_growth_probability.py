"""
Bayesian exponential growth model: weekly P(gamma > 0) for GT and PHC series (Text S2).

The weekly (unsmoothed) series are min-max rescaled to [1, 2] and y(t) = beta * exp(gamma (t - t0)) + e(t)
is fitted in 8-week sliding windows (Metropolis-Hastings within Gibbs). P(gamma > 0) is assigned to the
last week of each window; the first 7 weeks have no estimate.

The sampler was run without a fixed seed, so a new run gives slightly different probabilities. The run used
in the paper is archived in results/growth_signals/growth_probability.csv and is not overwritten: this
script writes to growth_probability_rerun.csv. A full run (81 combinations) takes several hours; use
--states and --categories to run a subset.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import invgamma, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (CATEGORIES, GROWTH, MA_WINDOW, STATES, gt_category_total, load_gt,
                    load_phc_state, minmax_100, phc_rate)

WINDOW = 8


def exponential_model(t, beta, gamma, t0):
    return beta * np.exp(gamma * (t - t0))


def compute_log_likelihood(y, t, beta, gamma, sigma, t0):
    return np.sum(norm.logpdf(y, loc=exponential_model(t, beta, gamma, t0), scale=sigma))


def gibbs_sample_sigma(y, beta, gamma, t, t0, alpha1=4, alpha2=1):
    residuals = y - exponential_model(t, beta, gamma, t0)
    alpha_post = len(y) / 2 + alpha1
    beta_post = np.sum(residuals**2) / 2 + alpha2
    return invgamma.rvs(a=alpha_post, scale=beta_post)


def metropolis_hastings(y, t, t0=0, n_samples=5000, burn_in=500, thin=5,
                        beta_range=(0.01, 10), gamma_range=(-1, 1), proposal_sd=(0.1, 0.05)):
    samples = []
    beta, gamma, sigma = 1.0, 0.0, 1.0
    for _ in range(n_samples):
        beta_prop = np.clip(np.random.normal(beta, proposal_sd[0]), *beta_range)
        gamma_prop = np.clip(np.random.normal(gamma, proposal_sd[1]), *gamma_range)
        ll_current = compute_log_likelihood(y, t, beta, gamma, sigma, t0)
        ll_prop = compute_log_likelihood(y, t, beta_prop, gamma_prop, sigma, t0)
        if np.random.rand() < np.exp(ll_prop - ll_current):
            beta, gamma = beta_prop, gamma_prop
        sigma = gibbs_sample_sigma(y, beta, gamma, t, t0)
        samples.append((beta, gamma, sigma))
    return np.array(samples[burn_in::thin])


def growth_probability(y, window=WINDOW):
    """P(gamma > 0) by week; NaN in the first window - 1 weeks."""
    t = np.arange(len(y))
    y = (y - np.min(y)) / (np.max(y) - np.min(y) + 1e-8) + 1
    prob = np.full(len(y), np.nan)
    for start in range(len(y) - window + 1):
        t_win = t[start:start + window]
        samples = metropolis_hastings(y[start:start + window], t_win, t0=t_win[0])
        prob[start + window - 1] = np.mean(samples[:, 1] > 0)
    return prob


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", nargs="+", default=STATES, choices=STATES)
    parser.add_argument("--categories", nargs="+", default=CATEGORIES, choices=CATEGORIES)
    parser.add_argument("--out", default="growth_probability_rerun.csv")
    args = parser.parse_args()

    gt, phc = load_gt(), load_phc_state()
    parts = []
    for state in args.states:
        rate = phc_rate(phc, state).rename("phc")
        for category in args.categories:
            t_start = time.time()
            total = gt_category_total(gt, category, state)
            g = (total / total.max() * 100).rename("gt")
            d = pd.concat([g, rate], axis=1, join="inner").sort_index()
            d["gt"] = minmax_100(d["gt"])
            parts.append(pd.DataFrame({
                "state": state, "category": category, "date": d.index,
                "gt_normalized": d["gt"].values,
                "gt_normalized_ma5": d["gt"].rolling(MA_WINDOW, min_periods=1).mean().values,
                "p_growth_gt": growth_probability(d["gt"].to_numpy()),
                "p_growth_phc": growth_probability(d["phc"].to_numpy()),
            }))
            pd.concat(parts, ignore_index=True).to_csv(GROWTH / args.out, index=False)
            print(f"{state} {category}: {time.time() - t_start:.0f} s", flush=True)
