from __future__ import annotations

import pandas as pd


def to_naive_utc(series: pd.Series) -> pd.Series:
    s = pd.to_datetime(series, utc=True, errors="coerce")
    return s.dt.tz_localize(None)
