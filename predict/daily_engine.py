"""日线（1D）下一根方向预测。

与 5m 双引擎隔离：读本地 1D（无则由 5m 聚合），因果特征 + 简易趋势/反转混合。
标签：已收盘日 close → 猜下一交易日涨跌。
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .direction import direction_from_prob

logger = logging.getLogger("predict.daily_engine")


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=max(3, period // 2)).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=max(3, period // 2)).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _df_to_tv_bars(df: pd.DataFrame) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        ts = row["ts"]
        if hasattr(ts, "timestamp"):
            t = int(pd.Timestamp(ts).tz_convert("UTC").timestamp()) if getattr(ts, "tzinfo", None) else int(pd.Timestamp(ts, tz="UTC").timestamp())
        else:
            t = int(pd.Timestamp(ts, tz="UTC").timestamp())
        out.append({
            "time": t,
            "open": round(float(row["open"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
            "close": round(float(row["close"]), 2),
        })
    return out


def load_daily_ohlcv(limit: int = 800) -> Tuple[pd.DataFrame, str]:
    from data.history_store import load_ohlcv
    df = load_ohlcv(symbol="BTC-USDT-SWAP", bar="1d", limit=limit)
    if df is not None and len(df) >= 60:
        if "vol" not in df.columns and "volume" in df.columns:
            df = df.copy()
            df["vol"] = df["volume"]
        return df.reset_index(drop=True), "okx_history:1d"
    for b in ("1D", "1day", "day"):
        df = load_ohlcv(symbol="BTC-USDT-SWAP", bar=b, limit=limit)
        if df is not None and len(df) >= 60:
            if "vol" not in df.columns and "volume" in df.columns:
                df = df.copy()
                df["vol"] = df["volume"]
            return df.reset_index(drop=True), f"okx_history:{b}"
    df5 = load_ohlcv(symbol="BTC-USDT-SWAP", bar="5m", limit=min(limit * 300, 200000))
    if df5 is None or len(df5) < 500:
        return pd.DataFrame(), "none"
    d = df5.copy()
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    d = d.set_index("ts")
    ohlc = d.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "vol": "sum"}).dropna(subset=["open", "high", "low", "close"])
    ohlc = ohlc.reset_index()
    ohlc["volume"] = ohlc["vol"]
    if len(ohlc) > limit:
        ohlc = ohlc.tail(limit).reset_index(drop=True)
    return ohlc, "resampled_5m→1d"


def compute_daily_features(df: pd.DataFrame) -> Dict[str, float]:
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["vol"].astype(float) if "vol" in df.columns else pd.Series(1.0, index=df.index)
    ret1 = close.pct_change(1)
    ret5 = close.pct_change(5)
    ret20 = close.pct_change(20)
    ma20 = close.rolling(20, min_periods=10).mean()
    ma60 = close.rolling(60, min_periods=20).mean()
    ma_dev20 = float(close.iloc[-1] / ma20.iloc[-1] - 1.0) if pd.notna(ma20.iloc[-1]) else 0.0
    ma_dev60 = float(close.iloc[-1] / ma60.iloc[-1] - 1.0) if pd.notna(ma60.iloc[-1]) else 0.0
    rsi = _rsi(close, 14)
    rsi_last = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0
    vol_ma = vol.rolling(20, min_periods=5).mean()
    vol_chg = float(vol.iloc[-1] / (vol_ma.iloc[-1] + 1e-12) - 1.0) if pd.notna(vol_ma.iloc[-1]) else 0.0
    hh = float(high.iloc[-20:].max())
    ll = float(low.iloc[-20:].min())
    range_pos = (float(close.iloc[-1]) - ll) / (hh - ll + 1e-12)
    rv20 = float(ret1.iloc[-20:].std() or 1e-8)
    rv60 = float(ret1.iloc[-60:].std() or 1e-8) if len(ret1) >= 60 else rv20
    vol_ratio = rv20 / (rv60 + 1e-12)
    up5 = int((ret1.iloc[-5:] > 0).sum()) if len(ret1) >= 5 else 2
    return {
        "ret_1": float(ret1.iloc[-1] or 0),
        "ret_5": float(ret5.iloc[-1] or 0),
        "ret_20": float(ret20.iloc[-1] or 0),
        "ma_dev_20": ma_dev20,
        "ma_dev_60": ma_dev60,
        "rsi_14": rsi_last,
        "vol_chg": vol_chg,
        "range_pos": range_pos,
        "vol_ratio": vol_ratio,
        "up_days_5": up5,
        "last_close": float(close.iloc[-1]),
    }


def score_daily(feat: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    trend = (
        0.35 * np.tanh(feat["ret_5"] * 8)
        + 0.25 * np.tanh(feat["ret_20"] * 4)
        + 0.20 * np.tanh(feat["ma_dev_20"] * 15)
        + 0.10 * np.tanh(feat["ma_dev_60"] * 10)
        + 0.10 * ((feat["up_days_5"] - 2.5) / 2.5)
    )
    rsi_z = (feat["rsi_14"] - 50.0) / 50.0
    revert = -0.55 * np.tanh(rsi_z * 1.4) - 0.45 * np.tanh((feat["range_pos"] - 0.5) * 2.5)
    vol_pen = float(np.clip(feat["vol_ratio"] - 1.0, -0.4, 1.2))
    trend_w = float(np.clip(0.72 - 0.18 * vol_pen, 0.45, 0.80))
    score = float(np.clip(trend_w * trend + (1.0 - trend_w) * revert + 0.05 * np.tanh(feat["vol_chg"]), -1.0, 1.0))
    return score, {"trend": float(trend), "revert": float(revert), "trend_w": trend_w, "vol_pen": vol_pen}


class DailyEngineService:
    """独立 1D 预测服务（不改 5m DualEngine）。"""

    def __init__(self) -> None:
        self._cache: Optional[Dict[str, Any]] = None
        self._cache_ts: float = 0.0
        self._ttl: float = 120.0

    def run(self, force: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        if not force and self._cache and (now - self._cache_ts) < self._ttl:
            out = dict(self._cache)
            out["cached"] = True
            out["cache_age_sec"] = round(now - self._cache_ts, 2)
            return out
        t0 = time.monotonic()
        df, source = load_daily_ohlcv(limit=900)
        if df is None or len(df) < 80:
            return {"ok": False, "error": "1d history too short", "source": source, "n": 0 if df is None else len(df)}
        df = df.copy()
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        last_ts = df["ts"].iloc[-1]
        age_h = (datetime.now(timezone.utc) - last_ts.to_pydatetime()).total_seconds() / 3600.0
        forming = age_h < 20.0
        if forming and len(df) > 80:
            closed = df.iloc[:-1].copy()
            forming_row = df.iloc[-1]
        else:
            closed = df
            forming_row = None
            forming = False
        feat = compute_daily_features(closed)
        score, parts = score_daily(feat)
        prob_up = float(np.clip(1.0 / (1.0 + np.exp(-2.0 * score)), 0.08, 0.92))
        d = direction_from_prob(prob_up)
        bars = _df_to_tv_bars(closed.tail(400))
        live = None
        if forming_row is not None:
            live = {
                "time": int(pd.Timestamp(forming_row["ts"]).tz_convert("UTC").timestamp()),
                "open": round(float(forming_row["open"]), 2),
                "high": round(float(forming_row["high"]), 2),
                "low": round(float(forming_row["low"]), 2),
                "close": round(float(forming_row["close"]), 2),
                "forming": True,
            }
        acc_info = self._quick_acc(closed.tail(200))
        payload = {
            "ok": True,
            "period": "1d",
            "horizon": "next_day",
            "source": source,
            "n_bars": len(closed),
            "forming_today": forming,
            "features": {k: round(v, 6) if isinstance(v, float) else v for k, v in feat.items()},
            "score_parts": {k: round(v, 4) for k, v in parts.items()},
            "consensus": {**d, "avg_prob_up": round(prob_up, 4), "signal_strength": round(score, 4), "agree": True},
            "trend": {
                "direction": "UP" if feat["ret_20"] >= 0 else "DOWN",
                "ret_5": round(feat["ret_5"], 5),
                "ret_20": round(feat["ret_20"], 5),
                "ma_dev_20": round(feat["ma_dev_20"], 5),
                "rsi_14": round(feat["rsi_14"], 2),
            },
            "quick_backtest": acc_info,
            "klines_1d": {"bars": bars, "live": live, "interval": "1d", "source": source, "n": len(bars)},
            "state": {
                "last_price": round(feat["last_close"], 2),
                "period": "1d",
                "server_time_utc": datetime.now(timezone.utc).isoformat(),
            },
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "cached": False,
            "note": "1D 猜下一交易日涨跌；与 5m 引擎完全隔离。",
        }
        self._cache = payload
        self._cache_ts = time.monotonic()
        return payload

    def _quick_acc(self, df: pd.DataFrame) -> Dict[str, Any]:
        if len(df) < 100:
            return {"ok": False, "n": 0}
        correct = 0
        n = 0
        start = max(60, len(df) - 120)
        for i in range(start, len(df) - 1):
            sub = df.iloc[: i + 1]
            feat = compute_daily_features(sub)
            score, _ = score_daily(feat)
            pred_up = 1 if (1.0 / (1.0 + np.exp(-2.0 * score))) >= 0.5 else 0
            actual_up = 1 if float(df["close"].iloc[i + 1]) > float(df["close"].iloc[i]) else 0
            correct += int(pred_up == actual_up)
            n += 1
        return {"ok": True, "n": n, "accuracy": round(correct / n if n else 0.0, 4), "correct": correct}
