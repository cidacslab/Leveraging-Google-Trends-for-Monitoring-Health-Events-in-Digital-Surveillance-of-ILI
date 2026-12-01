"""
Retrieve the Google Trends series used in the study (pytrends).

Each term is queried individually for each federative unit, in one request covering the whole
study period (web search, all categories). Terms without enough search volume in a state are
recorded with -1 and excluded from the analyses. Responses are cached, so the script can be
resumed after an interruption.

Google Trends values are based on samples and may change between retrievals: the data used in
the paper were retrieved on 10 March 2026 and are in data/google_trends_weekly_state.csv. This
script writes to a different file, so that the archived data are never overwritten.
"""
import sys
import time
from pathlib import Path

import pandas as pd
from pytrends.exceptions import TooManyRequestsError
from pytrends.request import TrendReq
from requests.exceptions import RetryError, Timeout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, STATES, STUDY_END, STUDY_START, TERMS

TIMEFRAME = f"{STUDY_START} {STUDY_END}"
MAX_ATTEMPTS = 5
CACHE = DATA / "google_trends_cache"
OUT = DATA / "google_trends_weekly_state_new.csv"


def fetch(trends, term, state):
    for _ in range(MAX_ATTEMPTS):
        try:
            trends.build_payload([term], cat=0, timeframe=TIMEFRAME, geo=f"BR-{state}", gprop="")
            df = trends.interest_over_time()
            time.sleep(3)   # avoid being blocked
            if df.empty:
                dates = pd.date_range(STUDY_START, STUDY_END, freq="W-SUN")
                return pd.DataFrame({"date": dates, "search_interest": -1})
            return df[term].rename("search_interest").rename_axis("date").reset_index()
        except (TooManyRequestsError, RetryError):
            time.sleep(120)
        except Timeout:
            time.sleep(10)
    raise RuntimeError(f"No response for '{term}' in {state}")


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    trends = TrendReq(timeout=(10, 25), retries=3)
    parts = []
    for category, terms in TERMS.items():
        for term in terms:
            for state in STATES:
                path = CACHE / f"{state}_{term.replace(' ', '_')}.csv"
                if not path.exists():
                    fetch(trends, term, state).to_csv(path, index=False)
                parts.append(pd.read_csv(path).assign(state=state, keyword=term))
    out = pd.concat(parts, ignore_index=True)[["date", "state", "keyword", "search_interest"]]
    out.to_csv(OUT, index=False)
    print("Saved:", OUT.relative_to(DATA.parent))
