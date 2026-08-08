"""时间戳规范化：统一为 timezone-naive（UTC 墙钟时间）。"""
from __future__ import annotations

import pandas as pd


def to_naive_utc(series_or_val):
    """转为无时区时间，避免 .astype(datetime64[ns]) 在 tz-aware 上报错。"""
    s = pd.to_datetime(series_or_val, utc=True, errors="coerce")
    if isinstance(s, pd.DatetimeIndex):
        if s.tz is not None:
            s = s.tz_convert("UTC").tz_localize(None)
        return s
    if isinstance(s, pd.Series):
        if getattr(s.dt, "tz", None) is not None:
            s = s.dt.tz_convert("UTC").dt.tz_localize(None)
        return s
    if isinstance(s, pd.Timestamp) and s.tzinfo is not None:
        s = s.tz_convert("UTC").tz_localize(None)
    return s
