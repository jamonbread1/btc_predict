"""
双引擎服务（优化版）
- 共享 OKXClient
- 5m 历史短缓存，减少重复请求
- 输出引擎共识（agreement）
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from btc_predict.data import LiveFetcher
from btc_predict.okx import OKXClient
from .factor_engine import FactorEngine
from .stat_engine import StatBucketEngine

logger = logging.getLogger("btc_predict.predict.dual_engine")

PERIOD_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}


def _candles_raw_to_df(raw: List[List[str]]) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "vol", "confirm"])
    rows = []
    for r in raw:
        rows.append(
            {
                "ts": pd.to_datetime(int(r[0]), unit="ms", utc=True),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "vol": float(r[5]),
                "confirm": int(r[8]) if len(r) > 8 else 0,
            }
        )
    return pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)


def _df_to_tv_bars(df: pd.DataFrame) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        ts = row["ts"]
        t = int(ts.timestamp()) if hasattr(ts, "timestamp") else int(pd.Timestamp(ts).timestamp())
        out.append(
            {
                "time": t,
                "open": round(float(row["open"]), 2),
                "high": round(float(row["high"]), 2),
                "low": round(float(row["low"]), 2),
                "close": round(float(row["close"]), 2),
            }
        )
    return out


def _synthesize_current_5m(candles_1m: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if candles_1m is None or candles_1m.empty:
        return None
    now = datetime.now(timezone.utc)
    epoch = int(now.timestamp())
    period_start_ts = epoch - (epoch % 300)
    period_start = datetime.fromtimestamp(period_start_ts, tz=timezone.utc)
    mask = candles_1m["ts"] >= period_start
    chunk = candles_1m.loc[mask]
    if chunk.empty:
        last = candles_1m.iloc[-1]
        return {
            "time": period_start_ts,
            "open": round(float(last["open"]), 2),
            "high": round(float(last["high"]), 2),
            "low": round(float(last["low"]), 2),
            "close": round(float(last["close"]), 2),
            "forming": True,
        }
    return {
        "time": period_start_ts,
        "open": round(float(chunk["open"].iloc[0]), 2),
        "high": round(float(chunk["high"].max()), 2),
        "low": round(float(chunk["low"].min()), 2),
        "close": round(float(chunk["close"].iloc[-1]), 2),
        "forming": True,
    }


def _agreement(factor_dir: str, stat_dir: str, fp: float, sp: float) -> Dict[str, Any]:
    """双引擎共识。"""
    same = factor_dir == stat_dir and factor_dir != "NEUTRAL"
    both_neutral = factor_dir == "NEUTRAL" and stat_dir == "NEUTRAL"
    avg_prob = (fp + sp) / 2.0
    if same:
        consensus = factor_dir
        strength = abs(avg_prob - 0.5) * 2
    elif both_neutral:
        consensus = "NEUTRAL"
        strength = 0.0
    else:
        consensus = "NEUTRAL"  # 分歧时观望
        strength = abs(fp - sp)
    return {
        "direction": consensus,
        "agree": same,
        "avg_prob_up": round(avg_prob, 4),
        "divergence": round(abs(fp - sp), 4),
        "strength": round(float(strength), 4),
    }


class DualEngineService:
    def __init__(self) -> None:
        self.client = OKXClient()
        self.fetcher = LiveFetcher(
            inst_id="BTC-USDT", swap_inst_id="BTC-USDT-SWAP", client=self.client
        )
        self.factor = FactorEngine(bar="1m", lookback=150, use_registry=True)
        self.stat = StatBucketEngine(bar="1m", lookback=400)
        self._cache_5m: Optional[List[Dict[str, Any]]] = None
        self._cache_5m_ts: float = 0.0
        self._cache_5m_ttl: float = 45.0  # 秒

    def _period_state(self, candles_1m: pd.DataFrame, period: str) -> Dict[str, Any]:
        minutes = PERIOD_MINUTES.get(period, 15)
        now = datetime.now(timezone.utc)
        if candles_1m is None or candles_1m.empty:
            return {
                "period": period,
                "period_open": None,
                "last_price": None,
                "period_return_pct": None,
                "remaining_sec": None,
                "offset_min": None,
            }
        last_price = float(candles_1m["close"].iloc[-1])
        epoch = int(now.timestamp())
        period_start_ts = epoch - (epoch % (minutes * 60))
        period_start = datetime.fromtimestamp(period_start_ts, tz=timezone.utc)
        remaining = minutes * 60 - (epoch - period_start_ts)
        mask = candles_1m["ts"] >= period_start
        period_open = (
            float(candles_1m.loc[mask, "open"].iloc[0])
            if mask.any()
            else float(candles_1m["open"].iloc[-1])
        )
        ret_pct = (last_price / period_open - 1.0) * 100.0 if period_open else 0.0
        return {
            "period": period,
            "period_open": round(period_open, 2),
            "last_price": round(last_price, 2),
            "period_return_pct": round(ret_pct, 4),
            "remaining_sec": int(remaining),
            "offset_min": int((epoch - period_start_ts) // 60),
            "server_time": now.isoformat(),
        }

    def _build_klines_5m(self, candles_1m: pd.DataFrame, hist_limit: int = 120) -> Dict[str, Any]:
        now_mono = time.monotonic()
        hist_bars: List[Dict[str, Any]] = []

        if self._cache_5m and (now_mono - self._cache_5m_ts) < self._cache_5m_ttl:
            hist_bars = list(self._cache_5m)
        else:
            try:
                raw_5m = self.client.get_candles(inst_id="BTC-USDT", bar="5m", limit=hist_limit)
                df_5m = _candles_raw_to_df(raw_5m)
                if "confirm" in df_5m.columns and df_5m["confirm"].notna().any():
                    closed = df_5m[df_5m["confirm"] == 1]
                    if closed.empty:
                        closed = df_5m.iloc[:-1] if len(df_5m) > 1 else df_5m
                else:
                    closed = df_5m.iloc[:-1] if len(df_5m) > 1 else df_5m
                hist_bars = _df_to_tv_bars(closed)
                self._cache_5m = hist_bars
                self._cache_5m_ts = now_mono
            except Exception as e:
                logger.warning("拉取官方 5m 失败: %s", e)
                if self._cache_5m:
                    hist_bars = list(self._cache_5m)

        live_bar = _synthesize_current_5m(candles_1m)
        bars = list(hist_bars)
        if live_bar is not None:
            clean = {k: v for k, v in live_bar.items() if k != "forming"}
            if bars and bars[-1]["time"] == live_bar["time"]:
                bars[-1] = clean
            elif not bars or bars[-1]["time"] < live_bar["time"]:
                bars.append(clean)

        return {"bars": bars, "live": live_bar, "interval": "5m"}

    def run(self, period: str = "15m", include_taker: bool = False) -> Dict[str, Any]:
        period = period if period in PERIOD_MINUTES else "15m"
        snap = self.fetcher.fetch(candle_limit=400, include_taker=include_taker)
        candles = snap.candles_1m

        factor_pred = self.factor.predict(candles)
        stat_pred = self.stat.predict(candles)
        state = self._period_state(candles, period)
        klines = self._build_klines_5m(candles, hist_limit=120)

        consensus = _agreement(
            factor_pred.direction,
            stat_pred.direction,
            factor_pred.prob_up,
            stat_pred.prob_up,
        )

        return {
            "ok": True,
            "period": period,
            "state": state,
            "factor": factor_pred.to_dict(),
            "stat": stat_pred.to_dict(),
            "consensus": consensus,
            "klines_5m": klines,
            "bin_sample_count": self.stat.last_bin_count,
            "candles_n": len(candles),
        }
