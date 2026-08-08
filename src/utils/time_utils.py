"""时间戳规范化：统一为 timezone-naive（UTC 墙钟时间）。"""
from __future__ import annotations

import pandas as pd


def to_naive_utc(series_or_val):
    """转为无时区 + 统一 ns 精度。

    pandas 2.x 的 to_datetime 会按来源推断 s/us/ns 不同分辨率，
    混合精度会让 merge_asof 等时间合并直接报错，这里统一压成 datetime64[ns]。
    """
    s = pd.to_datetime(series_or_val, utc=True, errors="coerce")
    if isinstance(s, pd.DatetimeIndex):
        if s.tz is not None:
            s = s.tz_convert("UTC").tz_localize(None)
        return s.astype("datetime64[ns]")
    if isinstance(s, pd.Series):
        if getattr(s.dt, "tz", None) is not None:
            s = s.dt.tz_convert("UTC").dt.tz_localize(None)
        return s.astype("datetime64[ns]")
    if isinstance(s, pd.Timestamp) and s.tzinfo is not None:
        s = s.tz_convert("UTC").tz_localize(None)
    return s
