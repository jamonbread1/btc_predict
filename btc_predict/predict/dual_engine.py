"""
双引擎服务：因子引擎 + 统计引擎并行，供实时界面调用。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd

from btc_predict.data import LiveFetcher
from .factor_engine import FactorEngine
from .stat_engine import StatBucketEngine
from .single_bar import PredictionResult

logger = logging.getLogger("btc_predict.predict.dual_engine")

# 周期分钟数
PERIOD_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """把 1m 聚合成更高周期。"""
    if df.empty:
        return df
    x = df.set_index("ts")
    ohlc = x.resample(rule).agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "vol": "sum",
        }
    ).dropna(subset=["close"])
    ohlc = ohlc.reset_index()
    return ohlc


class DualEngineService:
    """
    一次拉 1m 数据，同时跑因子引擎与统计引擎，
    并支持 5m / 15m / 1h 展示周期（用 1m 聚合）。
    """

    def __init__(self) -> None:
        self.fetcher = LiveFetcher(inst_id="BTC-USDT", swap_inst_id="BTC-USDT-SWAP")
        self.factor = FactorEngine(bar="1m", lookback=120)
        self.stat = StatBucketEngine(bar="1m", lookback=300)
        self._history: List[Dict[str, Any]] = []  # 概率曲线缓存

    def _period_state(self, candles_1m: pd.DataFrame, period: str) -> Dict[str, Any]:
        """当前展示周期的 open / 涨跌幅 / 剩余时间等。"""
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
        # 当前周期起点（UTC 对齐）
        epoch = int(now.timestamp())
        period_start_ts = epoch - (epoch % (minutes * 60))
        period_start = datetime.fromtimestamp(period_start_ts, tz=timezone.utc)
        remaining = minutes * 60 - (epoch - period_start_ts)

        # 找周期 open：周期开始后第一根 1m 的 open
        mask = candles_1m["ts"] >= period_start
        if mask.any():
            period_open = float(candles_1m.loc[mask, "open"].iloc[0])
        else:
            period_open = float(candles_1m["open"].iloc[-1])

        ret_pct = (last_price / period_open - 1.0) * 100.0 if period_open else 0.0
        offset_min = (epoch - period_start_ts) // 60

        return {
            "period": period,
            "period_open": round(period_open, 2),
            "last_price": round(last_price, 2),
            "period_return_pct": round(ret_pct, 4),
            "remaining_sec": int(remaining),
            "offset_min": int(offset_min),
            "server_time": now.isoformat(),
        }

    def run(self, period: str = "15m", include_taker: bool = False) -> Dict[str, Any]:
        period = period if period in PERIOD_MINUTES else "15m"

        snap = self.fetcher.fetch(candle_limit=360, include_taker=include_taker)
        candles = snap.candles_1m

        # 因子 & 统计 都基于 1m（更灵敏）；展示周期只影响「当前行情状态」
        factor_pred = self.factor.predict(candles)
        stat_pred = self.stat.predict(candles)

        state = self._period_state(candles, period)

        # 记录概率曲线点（最多保留最近 60 个点 ≈ 10 分钟 @10s）
        point = {
            "ts": factor_pred.ts.isoformat(),
            "factor_prob_up": factor_pred.prob_up,
            "stat_prob_up": stat_pred.prob_up,
        }
        self._history.append(point)
        self._history = self._history[-60:]

        return {
            "ok": True,
            "period": period,
            "state": state,
            "factor": factor_pred.to_dict(),
            "stat": stat_pred.to_dict(),
            "curve": list(self._history),
            "bin_sample_count": self.stat.last_bin_count,
            "candles_n": len(candles),
        }
