"""下一根 K 线价格区间估计"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def estimate_next_bar_range(
    candles: pd.DataFrame,
    prob_up: float,
    confidence: float = 0.5,
    bar: str = "1m",
    vol_window: int = 30,
) -> Dict[str, Any]:
    if candles is None or candles.empty:
        return {
            "bar": bar,
            "open": None,
            "close_point": None,
            "close_low": None,
            "close_high": None,
            "high": None,
            "low": None,
            "ret_point": None,
            "ret_sigma": None,
        }

    df = candles
    if "confirm" in df.columns and len(df) > 1 and int(df["confirm"].iloc[-1]) == 0:
        df = df.iloc[:-1]

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    last = float(close.iloc[-1])

    ret = close.pct_change().dropna()
    window = min(vol_window, max(10, len(ret)))
    sigma = float(ret.iloc[-window:].std(ddof=1) or 1e-6)
    edge = (prob_up - 0.5) * 2.0
    k = 0.35 + 0.45 * float(np.clip(confidence, 0, 1))
    mu = edge * k * sigma

    z60, z80 = 0.84, 1.28
    close_point = last * (1.0 + mu)
    close_low_60 = last * (1.0 + mu - z60 * sigma)
    close_high_60 = last * (1.0 + mu + z60 * sigma)
    close_low_80 = last * (1.0 + mu - z80 * sigma)
    close_high_80 = last * (1.0 + mu + z80 * sigma)

    rng = ((high - low) / close.replace(0, np.nan)).iloc[-window:].dropna()
    typ_range = float(rng.median()) if len(rng) else sigma * 2
    exp_high = max(close_point, last) * (1.0 + typ_range * 0.55)
    exp_low = min(close_point, last) * (1.0 - typ_range * 0.55)
    exp_high = max(exp_high, last, close_point)
    exp_low = min(exp_low, last, close_point)

    return {
        "bar": bar,
        "open": round(last, 2),
        "close_point": round(close_point, 2),
        "close_low": round(close_low_60, 2),
        "close_high": round(close_high_60, 2),
        "close_low_80": round(close_low_80, 2),
        "close_high_80": round(close_high_80, 2),
        "high": round(exp_high, 2),
        "low": round(exp_low, 2),
        "ret_point": round(mu * 100, 4),
        "ret_sigma": round(sigma * 100, 4),
        "edge": round(edge, 4),
    }
