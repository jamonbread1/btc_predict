"""
原子特征库（5 分钟标度）。

防未来函数约定：
- 禁止任何全局 mean/std（全样本）
- 标准化一律 expanding 或 rolling
- 禁止 shift(-k) 用于特征（标签另算）
- 仅使用当前及过去 bar 信息
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# 5m 标度核心原子名（对外可枚举）
ATOM_NAMES: List[str] = [
    "ret_1",
    "ret_4",
    "ret_8",
    "ret_12",
    "vol_chg_4",
    "vol_chg_12",
    "rv_4",
    "rv_12",
    "ma_dev_20",
    "ma_dev_48",
    "rsi_dev_6",
    "rsi_dev_14",
    "range_pos_12",
    "range_pos_48",
    "vwap_dev_20",
    "close_loc_12",
    "vol_ratio_4_12",
    "ret_z_12",
    "ret_z_48",
]


def safe_zscore(series: pd.Series, window: Optional[int] = None, min_periods: int = 20) -> pd.Series:
    """无未来函数 z-score：expanding 或 rolling，禁止全局统计。"""
    s = series.astype(float)
    if window is None:
        mu = s.expanding(min_periods=min_periods).mean()
        sd = s.expanding(min_periods=min_periods).std(ddof=1)
    else:
        mu = s.rolling(window, min_periods=min_periods).mean()
        sd = s.rolling(window, min_periods=min_periods).std(ddof=1)
    return (s - mu) / sd.replace(0, np.nan)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder 风格 RSI，仅用过去数据。"""
    delta = close.diff()  # diff 默认 shift(1)，无未来
    gain = delta.clip(lower=0).rolling(period, min_periods=max(3, period // 2)).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=max(3, period // 2)).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_atom_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    输入 OHLCV（需 close/high/low，vol 或 volume）。
    全部特征因果：t 时刻只依赖 <= t 的数据。
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    if "vol" in df.columns:
        vol = df["vol"].astype(float)
    elif "volume" in df.columns:
        vol = df["volume"].astype(float)
    else:
        vol = pd.Series(1.0, index=df.index)

    out: Dict[str, pd.Series] = {}

    # —— 收益（仅向后看）——
    out["ret_1"] = close.pct_change(1)
    out["ret_4"] = close.pct_change(4)    # ~20 分钟
    out["ret_8"] = close.pct_change(8)    # ~40 分钟
    out["ret_12"] = close.pct_change(12)  # ~1 小时

    # —— 量能变化 ——
    vol_ma4 = vol.rolling(4, min_periods=2).mean()
    vol_ma12 = vol.rolling(12, min_periods=4).mean()
    out["vol_chg_4"] = vol / (vol_ma4 + 1e-12) - 1.0
    out["vol_chg_12"] = vol / (vol_ma12 + 1e-12) - 1.0
    out["vol_ratio_4_12"] = vol_ma4 / (vol_ma12 + 1e-12)

    # —— 实现波动（高低价差）——
    hl = (high / low - 1.0).replace([np.inf, -np.inf], np.nan)
    out["rv_4"] = hl.rolling(4, min_periods=2).mean()
    out["rv_12"] = hl.rolling(12, min_periods=4).mean()

    # —— 均线偏离（rolling mean，非全局）——
    for w in (20, 48):
        ma = close.rolling(w, min_periods=max(5, w // 3)).mean()
        out[f"ma_dev_{w}"] = close / (ma + 1e-12) - 1.0

    # —— RSI 偏离 0.5 ——
    for p in (6, 14):
        rsi = _rsi(close, p)
        out[f"rsi_dev_{p}"] = (rsi - 50.0) / 50.0

    # —— 区间位置 ——
    for w in (12, 48):
        hh = high.rolling(w, min_periods=max(3, w // 4)).max()
        ll = low.rolling(w, min_periods=max(3, w // 4)).min()
        out[f"range_pos_{w}"] = (close - ll) / (hh - ll + 1e-12)

    # —— VWAP 偏离（滚动窗口，非会话全局）——
    w = 20
    pv = (vol * close).rolling(w, min_periods=max(5, w // 3)).sum()
    vv = vol.rolling(w, min_periods=max(5, w // 3)).sum()
    vwap = pv / (vv + 1e-12)
    out["vwap_dev_20"] = close / (vwap + 1e-12) - 1.0

    out["close_loc_12"] = out["range_pos_12"]

    # —— 收益 z-score：rolling，禁止全局 ——
    ret1 = out["ret_1"]
    out["ret_z_12"] = safe_zscore(ret1, window=12, min_periods=8)
    out["ret_z_48"] = safe_zscore(ret1, window=48, min_periods=20)

    # 可选：外部注入的 Polymarket 列（历史对齐时才有）
    for col in ("pm_prob", "pm_prob_dir", "pm_prob_chg", "pm_prob_mom"):
        if col in df.columns:
            out[col] = df[col].astype(float)

    mat = pd.DataFrame(out, index=df.index)
    return mat.replace([np.inf, -np.inf], np.nan)
