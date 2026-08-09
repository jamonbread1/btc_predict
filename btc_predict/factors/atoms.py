"""
原子特征库：可组合的基础序列。
挖掘器在这些原子上搜索表达式 / 窗口组合。
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

ATOM_NAMES: List[str] = [
    "ret_1",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_z_20",
    "ret_z_40",
    "vol_10",
    "vol_30",
    "vol_ratio_10_30",
    "rsi_14",
    "rsi_dev_14",
    "ma_dev_20",
    "ma_dev_40",
    "range_pos_20",
    "range_pos_40",
    "vol_chg_20",
    "hl_range_10",
    "close_loc_10",
]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=max(3, period // 2)).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=max(3, period // 2)).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_atom_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    输入 OHLCV DataFrame（需 close, high, low, vol），
    返回与 index 对齐的原子特征矩阵。
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["vol"].astype(float) if "vol" in df.columns else pd.Series(1.0, index=df.index)

    ret1 = close.pct_change()
    out: Dict[str, pd.Series] = {}
    out["ret_1"] = ret1
    out["ret_3"] = close.pct_change(3)
    out["ret_5"] = close.pct_change(5)
    out["ret_10"] = close.pct_change(10)

    for w in (20, 40):
        mu = ret1.rolling(w, min_periods=max(5, w // 3)).mean()
        sd = ret1.rolling(w, min_periods=max(5, w // 3)).std(ddof=1)
        out[f"ret_z_{w}"] = (ret1 - mu) / sd.replace(0, np.nan)

    out["vol_10"] = ret1.rolling(10, min_periods=5).std()
    out["vol_30"] = ret1.rolling(30, min_periods=10).std()
    out["vol_ratio_10_30"] = out["vol_10"] / out["vol_30"].replace(0, np.nan)

    rsi = _rsi(close, 14)
    out["rsi_14"] = rsi
    out["rsi_dev_14"] = (rsi - 50.0) / 50.0

    for w in (20, 40):
        ma = close.rolling(w, min_periods=max(5, w // 3)).mean()
        out[f"ma_dev_{w}"] = close / ma - 1.0

    for w in (20, 40):
        hh = high.rolling(w, min_periods=5).max()
        ll = low.rolling(w, min_periods=5).min()
        out[f"range_pos_{w}"] = (close - ll) / (hh - ll + 1e-12)

    vol_ma = vol.rolling(20, min_periods=5).mean()
    out["vol_chg_20"] = vol / (vol_ma + 1e-12) - 1.0

    out["hl_range_10"] = (high.rolling(10).max() - low.rolling(10).min()) / close
    out["close_loc_10"] = (close - low.rolling(10).min()) / (
        high.rolling(10).max() - low.rolling(10).min() + 1e-12
    )

    mat = pd.DataFrame(out, index=df.index)
    return mat.replace([np.inf, -np.inf], np.nan)
