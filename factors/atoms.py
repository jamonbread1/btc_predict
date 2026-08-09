"""
原子特征库（5 分钟标度）。

防未来函数约定：
- 禁止任何全局 mean/std（全样本）
- 标准化一律 expanding 或 rolling
- 禁止 shift(-k) 用于特征（标签另算）
- 仅使用当前及过去 bar 信息

扩展来源（公开研究可复现的 OHLCV 代理，非抄代码）：
- WorldQuant 101 风格：动量/反转、波动压缩、量价偏离
- Amihud 非流动性、实现偏度
- 订单流代理：CVD / buy_vol-sell_vol（若 bars 有列）
- 微观结构代理：影线比、实体比、连续涨跌
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# 5m 标度核心原子名（对外可枚举）
ATOM_NAMES: List[str] = [
    # 收益 / 动量
    "ret_1",
    "ret_4",
    "ret_8",
    "ret_12",
    "ret_24",
    "mom_accel_4_12",
    # 量能
    "vol_chg_4",
    "vol_chg_12",
    "vol_ratio_4_12",
    "vol_z_24",
    # 波动
    "rv_4",
    "rv_12",
    "rv_ratio_4_24",
    "atr_pct_14",
    # 均线 / 趋势
    "ma_dev_20",
    "ma_dev_48",
    "ma_slope_20",
    # 摆动
    "rsi_dev_6",
    "rsi_dev_14",
    "bb_pos_20",
    "macd_hist_norm",
    # 区间位置
    "range_pos_12",
    "range_pos_48",
    "close_loc_12",
    "vwap_dev_20",
    # z / 统计
    "ret_z_12",
    "ret_z_48",
    "ret_skew_24",
    # K 线形态代理
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "streak_up",
    # 流动性 / 冲击
    "amihud_12",
    "kyle_proxy_12",
    # 订单流代理（有列才非空）
    "cvd_chg_12",
    "buy_pressure_12",
    "delta_z_24",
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
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=max(3, period // 2)).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=max(3, period // 2)).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _streak(up_mask: pd.Series) -> pd.Series:
    """连续 True 的长度，遇 False 归零（因果）。"""
    vals = up_mask.fillna(False).astype(int).values
    out = np.zeros(len(vals), dtype=float)
    run = 0
    for i, v in enumerate(vals):
        if v:
            run += 1
        else:
            run = 0
        out[i] = run
    return pd.Series(out, index=up_mask.index)


def compute_atom_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    输入 OHLCV（需 close/high/low，vol 或 volume）。
    可选：buy_vol / sell_vol / cvd。
    全部特征因果：t 时刻只依赖 <= t 的数据。
    """
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float) if "open" in df.columns else close
    if "vol" in df.columns:
        vol = df["vol"].astype(float)
    elif "volume" in df.columns:
        vol = df["volume"].astype(float)
    else:
        vol = pd.Series(1.0, index=df.index)

    out: Dict[str, pd.Series] = {}

    # —— 收益 / 动量 ——
    out["ret_1"] = close.pct_change(1)
    out["ret_4"] = close.pct_change(4)
    out["ret_8"] = close.pct_change(8)
    out["ret_12"] = close.pct_change(12)
    out["ret_24"] = close.pct_change(24)
    out["mom_accel_4_12"] = out["ret_4"] - out["ret_12"] / 3.0

    # —— 量能 ——
    vol_ma4 = vol.rolling(4, min_periods=2).mean()
    vol_ma12 = vol.rolling(12, min_periods=4).mean()
    out["vol_chg_4"] = vol / (vol_ma4 + 1e-12) - 1.0
    out["vol_chg_12"] = vol / (vol_ma12 + 1e-12) - 1.0
    out["vol_ratio_4_12"] = vol_ma4 / (vol_ma12 + 1e-12)
    out["vol_z_24"] = safe_zscore(vol, window=24, min_periods=12)

    # —— 实现波动 ——
    hl = (high / low - 1.0).replace([np.inf, -np.inf], np.nan)
    out["rv_4"] = hl.rolling(4, min_periods=2).mean()
    out["rv_12"] = hl.rolling(12, min_periods=4).mean()
    rv24 = hl.rolling(24, min_periods=8).mean()
    out["rv_ratio_4_24"] = out["rv_4"] / (rv24 + 1e-12)
    prev_c = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=5).mean()
    out["atr_pct_14"] = atr14 / (close + 1e-12)

    # —— 均线偏离 / 斜率 ——
    for w in (20, 48):
        ma = close.rolling(w, min_periods=max(5, w // 3)).mean()
        out[f"ma_dev_{w}"] = close / (ma + 1e-12) - 1.0
    ma20 = close.rolling(20, min_periods=8).mean()
    out["ma_slope_20"] = ma20.pct_change(4)

    # —— RSI ——
    for p in (6, 14):
        rsi = _rsi(close, p)
        out[f"rsi_dev_{p}"] = (rsi - 50.0) / 50.0

    # —— 布林位置 ——
    mid = close.rolling(20, min_periods=10).mean()
    sd = close.rolling(20, min_periods=10).std(ddof=1)
    upper = mid + 2.0 * sd
    lower = mid - 2.0 * sd
    out["bb_pos_20"] = (close - lower) / (upper - lower + 1e-12)

    # —— MACD 柱（归一化）——
    ema12 = close.ewm(span=12, adjust=False, min_periods=8).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=12).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False, min_periods=5).mean()
    hist = macd - signal
    out["macd_hist_norm"] = hist / (close.rolling(48, min_periods=20).std(ddof=1) + 1e-12)

    # —— 区间位置 ——
    for w in (12, 48):
        hh = high.rolling(w, min_periods=max(3, w // 4)).max()
        ll = low.rolling(w, min_periods=max(3, w // 4)).min()
        out[f"range_pos_{w}"] = (close - ll) / (hh - ll + 1e-12)
    out["close_loc_12"] = out["range_pos_12"]

    # —— VWAP 偏离 ——
    w = 20
    pv = (vol * close).rolling(w, min_periods=max(5, w // 3)).sum()
    vv = vol.rolling(w, min_periods=max(5, w // 3)).sum()
    vwap = pv / (vv + 1e-12)
    out["vwap_dev_20"] = close / (vwap + 1e-12) - 1.0

    # —— 收益 z / 偏度 ——
    ret1 = out["ret_1"]
    out["ret_z_12"] = safe_zscore(ret1, window=12, min_periods=8)
    out["ret_z_48"] = safe_zscore(ret1, window=48, min_periods=20)
    out["ret_skew_24"] = ret1.rolling(24, min_periods=12).skew()

    # —— K 线形态 ——
    rng = (high - low).replace(0, np.nan)
    body = (close - open_).abs()
    out["body_ratio"] = body / (rng + 1e-12)
    upper_wick = high - pd.concat([open_, close], axis=1).max(axis=1)
    lower_wick = pd.concat([open_, close], axis=1).min(axis=1) - low
    out["upper_wick_ratio"] = upper_wick.clip(lower=0) / (rng + 1e-12)
    out["lower_wick_ratio"] = lower_wick.clip(lower=0) / (rng + 1e-12)
    up_bar = close > open_
    out["streak_up"] = _streak(up_bar) / 10.0

    # —— Amihud / Kyle 代理 ——
    dollar = vol * close
    out["amihud_12"] = (ret1.abs() / (dollar + 1e-12)).rolling(12, min_periods=4).mean()
    out["kyle_proxy_12"] = (ret1.abs() / (vol + 1e-12)).rolling(12, min_periods=4).mean()

    # —— 订单流代理 ——
    if "cvd" in df.columns and float(df["cvd"].fillna(0).abs().sum()) > 0:
        cvd = df["cvd"].astype(float)
        out["cvd_chg_12"] = cvd.diff(12)
        out["delta_z_24"] = safe_zscore(cvd.diff(1), window=24, min_periods=12)
    else:
        signed = np.where(ret1 >= 0, vol, -vol)
        signed_s = pd.Series(signed, index=df.index)
        out["cvd_chg_12"] = signed_s.rolling(12, min_periods=4).sum()
        out["delta_z_24"] = safe_zscore(signed_s, window=24, min_periods=12)

    if "buy_vol" in df.columns and "sell_vol" in df.columns:
        bv = df["buy_vol"].astype(float)
        sv = df["sell_vol"].astype(float)
        if float((bv + sv).fillna(0).sum()) > 0:
            pressure = (bv - sv) / (bv + sv + 1e-12)
            out["buy_pressure_12"] = pressure.rolling(12, min_periods=4).mean()
        else:
            out["buy_pressure_12"] = (out["cvd_chg_12"] / (vol.rolling(12, min_periods=4).sum() + 1e-12))
    else:
        out["buy_pressure_12"] = out["cvd_chg_12"] / (vol.rolling(12, min_periods=4).sum() + 1e-12)

    for col in ("pm_prob", "pm_prob_dir", "pm_prob_chg", "pm_prob_mom"):
        if col in df.columns:
            out[col] = df[col].astype(float)

    mat = pd.DataFrame(out, index=df.index)
    return mat.replace([np.inf, -np.inf], np.nan)
