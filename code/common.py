"""Paths, term lists, labels and data loaders shared by all scripts."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORR = ROOT / "results" / "correlation"
GROWTH = ROOT / "results" / "growth_signals"
TABLES = ROOT / "results" / "tables"
FIG_MAIN = ROOT / "figures" / "main"
FIG_SUPP = ROOT / "figures" / "supplementary"
FIG_HIGHRES = ROOT / "figures" / "high_resolution"   # copies for journal submission
HIGHRES_DPI = 600

STUDY_START = "2023-01-01"   # first day (Sunday) of epidemiological week 2023-01
STUDY_END = "2025-08-10"     # first day (Sunday) of epidemiological week 2025-33

# Search terms by category (Table 1)
TERMS = {
    "diseases": ["coronavirus", "covid", "gripe", "resfriado", "h1n1"],
    "symptoms": ["coriza", "dor de cabeça", "dor de garganta", "falta de ar", "febre", "tosse"],
    "drugs": ["antitermico", "antitérmico", "ibuprofeno", "paracetamol", "benegrip", "cimegripe",
              "resfenol", "dipirona", "vick", "remédio para gripe", "remédio gripe", "remedio gripe",
              "medicamento para gripe", "remédio para covid", "remédio covid", "remedio covid",
              "medicamento para covid"],
}
CATEGORIES = list(TERMS)
CATEGORY_LABEL = {"diseases": "Diseases", "symptoms": "Symptoms", "drugs": "Drugs"}

# Line colours used in all figures
COLOR_GT = {"diseases": "#1f77b4", "symptoms": "#ff7f0e", "drugs": "#2ca02c"}
COLOR_PHC = "#cc0000"

REGION = {
    **dict.fromkeys(["AC", "AM", "AP", "PA", "RO", "RR", "TO"], "North"),
    **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "Northeast"),
    **dict.fromkeys(["DF", "GO", "MS", "MT"], "Centre-West"),
    **dict.fromkeys(["ES", "MG", "RJ", "SP"], "Southeast"),
    **dict.fromkeys(["PR", "RS", "SC"], "South"),
}
REGION_ORDER = ["North", "Northeast", "Centre-West", "Southeast", "South"]
COLOR_REGION = {"North": "#1b5e20", "Northeast": "#f2b705", "Centre-West": "#8b5a2b",
                "Southeast": "#b03a2e", "South": "#1e3a8a"}
STATES = sorted(REGION)

STABILITY_THRESHOLD = 0.50   # 95% CI lower bound of the median rolling correlation
GROWTH_THRESHOLD = 0.75      # P(gamma > 0)
MAX_LAG = 3                  # matching window, weeks
MA_WINDOW = 5                # moving average, weeks


def save_figure(fig, path, dpi=300):
    """Save a figure at `path` and high-resolution copies for submission.

    The copies go to figures/high_resolution/png (raster, HIGHRES_DPI) and
    figures/high_resolution/pdf (vector, with fonts embedded as TrueType).
    """
    import matplotlib as mpl

    path = Path(path)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    with mpl.rc_context({"pdf.fonttype": 42}):
        for ext, kw in (("png", {"dpi": HIGHRES_DPI}), ("pdf", {"metadata": {"CreationDate": None}})):
            out = FIG_HIGHRES / ext / f"{path.stem}.{ext}"
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, bbox_inches="tight", **kw)


def load_gt():
    """Google Trends series by state and term, without the terms with no data (-1)."""
    gt = pd.read_csv(DATA / "google_trends_weekly_state.csv", parse_dates=["date"])
    return gt[gt["search_interest"] != -1]


def gt_category_total(gt, category, state=None):
    """Weekly sum of all available terms of a category (one state, or Brazil if state is None)."""
    d = gt[gt["keyword"].isin(TERMS[category])]
    if state is not None:
        d = d[d["state"] == state]
    return d.groupby("date")["search_interest"].sum().sort_index().astype(float)


def _load_phc(name):
    path = DATA / name
    if not path.exists():
        raise SystemExit(f"data/{name} not found. The PHC data cannot be shared; see 'Data' in README.md.")
    return pd.read_csv(path, parse_dates=["date"])


def load_phc_state():
    return _load_phc("phc_ili_weekly_state.csv")


def load_phc_national():
    return _load_phc("phc_ili_weekly_national.csv")


def phc_rate(phc, state):
    """Weekly PHC encounters per 10,000 inhabitants in a state."""
    p = phc[phc["state"] == state].set_index("date").sort_index()
    return p["ili_encounters"] / p["population"] * 10000


def minmax_100(s):
    return (s - s.min()) / (s.max() - s.min()) * 100


def epi_week(date):
    """YYYY-WW label of the epidemiological week (Sunday to Saturday) containing `date` as its first day."""
    wed = pd.Timestamp(date) + pd.Timedelta(days=3)
    return f"{wed.year}-{(wed.dayofyear - 1) // 7 + 1:02d}"


def rolling_correlation(x, y, window):
    """Rolling Pearson correlation, indexed at the centre of each window."""
    values, index = [], []
    for i in range(len(x) - window + 1):
        a, b = x.iloc[i:i + window], y.iloc[i:i + window]
        if not (a.isna().any() or b.isna().any()):
            values.append(a.corr(b))
            index.append(x.index[i + window // 2])
    return pd.Series(values, index=index)


def match_growth_signals(phc_events, gt_signal, max_lag=MAX_LAG):
    """
    Match each PHC growth event (first week) to at most one GT growth week.

    Returns {event week index: lag or None}, where lag < 0 means GT preceded the event. The
    preceding or same-week GT signal (the earliest in [-max_lag, 0]) has priority; events left
    unmatched then take the nearest signal in [+1, +max_lag]. Each GT week is used once.
    """
    n = len(phc_events)
    used = np.zeros(n, dtype=bool)
    lag_of = {int(t): None for t in np.where(phc_events == 1)[0]}
    for offsets in (range(-max_lag, 1), range(1, max_lag + 1)):
        for t in lag_of:
            if lag_of[t] is not None:
                continue
            for k in offsets:
                u = t + k
                if 0 <= u < n and gt_signal[u] == 1 and not used[u]:
                    lag_of[t] = k
                    used[u] = True
                    break
    return lag_of


def near_phc_event(event_weeks, max_lag=MAX_LAG):
    """True for weeks within +/- max_lag weeks of a PHC growth event."""
    n = len(event_weeks)
    return np.array([event_weeks[max(0, t - max_lag):t + max_lag + 1].any() for t in range(n)])
