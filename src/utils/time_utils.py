"""统一把各类 ts 转成 naive UTC datetime，避免变成 1970 年。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _parse_one(v) -> pd.Timestamp:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return pd.NaT
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        ts = pd.Timestamp(v)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        return ts
    if isinstance(v, (int, float, np.integer, np.floating)):
        n = float(v)
        if not np.isfinite(n) or n <= 0:
            return pd.NaT
        abs_n = abs(n)
        if abs_n >= 1e17:
            unit = "ns"
        elif abs_n >= 1e14:
            unit = "us"
        elif abs_n >= 1e11:
            unit = "ms"
        else:
            unit = "s"
        return pd.to_datetime(int(n), unit=unit, utc=True).tz_localize(None)
    s = str(v).strip()
    if not s:
        return pd.NaT
    if s.isdigit():
        return _parse_one(int(s))
    ts = pd.to_datetime(s, utc=True, errors="coerce")
    if pd.isna(ts):
        return pd.NaT
    return ts.tz_localize(None)


def to_naive_utc(series: pd.Series) -> pd.Series:
    """Series → naive UTC datetime，自动识别 unix 秒/毫秒/字符串。"""
    if series is None or len(series) == 0:
        return pd.Series(dtype="datetime64[ns]")
    if pd.api.types.is_numeric_dtype(series):
        s = pd.to_numeric(series, errors="coerce")
        med = float(s.dropna().median()) if s.notna().any() else 0.0
        if med >= 1e17:
            unit = "ns"
        elif med >= 1e14:
            unit = "us"
        elif med >= 1e11:
            unit = "ms"
        else:
            unit = "s"
        out = pd.to_datetime(s.astype("Int64"), unit=unit, utc=True, errors="coerce")
        return out.dt.tz_localize(None)
    return series.map(_parse_one)


def to_unix_seconds(v) -> int:
    """任意 ts → unix 秒（前端 Lightweight Charts 用）。"""
    ts = _parse_one(v)
    if pd.isna(ts):
        return 0
    return int(ts.timestamp())
