"""
Growth signals (P(gamma > 0) >= 0.75), PHC growth events and GT-PHC matching within +/- 3 weeks.

PHC growth events: isolated growth weeks (no other growth week within the two preceding or two following
weeks) are removed, and consecutive growth weeks, allowing a one-week gap, are grouped; the first week of
each group is the PHC growth signal.

Sensitivity is computed on events; specificity, PPV and NPV on weeks, classified by whether the week lies
within +/- 3 weeks of a PHC growth event (TP1/FP1/FN1/TN1).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (CATEGORIES, GROWTH, GROWTH_THRESHOLD, STATES, match_growth_signals, near_phc_event)


def phc_growth_events(signal):
    """Returns (weeks belonging to a growth event, first week of each event) as 0/1 arrays."""
    s = pd.Series(signal)
    prev1, next1, prev2, next2 = (s.shift(k, fill_value=0) for k in (1, -1, 2, -2))
    isolated = (s == 1) & (prev1 == 0) & (next1 == 0) & (prev2 == 0) & (next2 == 0)
    clean = s.where(~isolated, 0)
    event = ((clean == 1) | ((clean == 0) & (clean.shift(-1) == 1) & (clean.shift() == 1))).astype(int)
    first = ((event == 1) & (event.shift(fill_value=0) == 0)).astype(int)
    return event.values, first.values


prob = pd.read_csv(GROWTH / "growth_probability.csv", parse_dates=["date"])
signals, counts = [], []
for category in CATEGORIES:
    for state in STATES:
        d = prob[(prob["state"] == state) & (prob["category"] == category)].sort_values("date")
        d = d.dropna(subset=["p_growth_gt", "p_growth_phc"]).reset_index(drop=True)
        gt = (d["p_growth_gt"] >= GROWTH_THRESHOLD).astype(int).values
        phc = (d["p_growth_phc"] >= GROWTH_THRESHOLD).astype(int).values
        event, first = phc_growth_events(phc)
        signals.append(pd.DataFrame({"state": state, "category": category, "date": d["date"], "gt_signal": gt,
                                     "phc_signal": phc, "phc_event_week": event, "phc_event_start": first}))

        lags = list(match_growth_signals(first, gt).values())
        near, on = near_phc_event(event), gt == 1
        missed = lags.count(None)
        counts.append({
            "state": state, "category": category, "events": len(lags),
            **{f"before_{k}wk": lags.count(-k) for k in (3, 2, 1)}, "same_week": lags.count(0),
            **{f"after_{k}wk": lags.count(k) for k in (1, 2, 3)}, "missed": missed,
            "TP": len(lags) - missed, "FN": missed,
            "TP1": int((near & on).sum()), "FP1": int((~near & on).sum()),
            "FN1": int((near & ~on).sum()), "TN1": int((~near & ~on).sum()),
        })

pd.concat(signals, ignore_index=True).to_csv(GROWTH / "growth_signals_weekly.csv", index=False)
c = pd.DataFrame(counts)
c.to_csv(GROWTH / "signal_matching_by_state.csv", index=False)
print(f"PHC growth events: {c['events'].sum()}, captured by GT: {c['TP'].sum()} "
      f"({100 * c['TP'].sum() / c['events'].sum():.1f}%)")
