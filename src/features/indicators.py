"""精简技术指标（仅数值特征，无泄漏）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_indicators(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    out = df.copy()
    c = out["close"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    v = out["volume"].astype(float)

    out["ret_1"] = c.pct_change(1)
    for lag in cfg.get("lags", [1, 2, 3, 6, 12, 24]):
        out[f"ret_lag_{lag}"] = out["ret_1"].shift(lag)

    for w in cfg.get("ema_windows", [5, 10, 20, 50]):
        ema = c.ewm(span=w, adjust=False).mean()
        out[f"ema_{w}"] = ema
        out[f"ema_dist_{w}"] = (c - ema) / (ema + 1e-12)

    period = int(cfg.get("rsi_period", 14))
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-12)
    out["rsi"] = 100 - (100 / (1 + rs))

    atr_p = int(cfg.get("atr_period", 14))
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr"] = tr.rolling(atr_p).mean()
    out["atr_pct"] = out["atr"] / (c + 1e-12)

    vw = int(cfg.get("volatility_window", 12))
    out["realized_vol"] = out["ret_1"].rolling(vw).std()

    out["hl_range"] = (h - l) / (c + 1e-12)
    out["volume_z"] = (v - v.rolling(24).mean()) / (v.rolling(24).std() + 1e-12)

    return out
