"""
双引擎服务：因子引擎 + 统计引擎并行，供实时界面调用。
并提供 5m K 线：历史官方 5m + 1m 合成的当前未完成 5m。
"""

from __future__ import annotations

import logging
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
    """转为 TradingView Lightweight Charts 所需格式（time 为 unix 秒）。"""
    out: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        ts = row["ts"]
        if hasattr(ts, "timestamp"):
            t = int(ts.timestamp())
        else:
            t = int(pd.Timestamp(ts).timestamp())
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
    """
    用 1m K 线合成「当前未收盘」的 5m K 线。
    5m 边界按 UTC 对齐：每小时的 0/5/10/... 分。
    """
    if candles_1m is None or candles_1m.empty:
        return None

    now = datetime.now(timezone.utc)
    epoch = int(now.timestamp())
    period_start_ts = epoch - (epoch % 300)  # 5 分钟 = 300 秒
    period_start = datetime.fromtimestamp(period_start_ts, tz=timezone.utc)

    mask = candles_1m["ts"] >= period_start
    chunk = candles_1m.loc[mask]
    if chunk.empty:
        # 若没有本周期 1m，用最新一根凑一个点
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


class DualEngineService:
    """
    一次拉数据，并行跑因子/统计引擎，并组装 5m K 线给前端图表。
    """

    def __init__(self) -> None:
        self.fetcher = LiveFetcher(inst_id="BTC-USDT", swap_inst_id="BTC-USDT-SWAP")
        self.client = OKXClient()
        self.factor = FactorEngine(bar="1m", lookback=120)
        self.stat = StatBucketEngine(bar="1m", lookback=300)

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

    def _build_klines_5m(self, candles_1m: pd.DataFrame, hist_limit: int = 120) -> Dict[str, Any]:
        """
        历史 5m（OKX 官方已收盘） + 当前用 1m 合成的未完成 5m。
        返回 TradingView 可用 bars 列表。
        """
        hist_bars: List[Dict[str, Any]] = []
        try:
            raw_5m = self.client.get_candles(inst_id="BTC-USDT", bar="5m", limit=hist_limit)
            df_5m = _candles_raw_to_df(raw_5m)
            # 只保留已确认收盘的（confirm==1）；若无 confirm 字段则全部用
            if "confirm" in df_5m.columns and df_5m["confirm"].notna().any():
                closed = df_5m[df_5m["confirm"] == 1]
                if closed.empty:
                    closed = df_5m.iloc[:-1] if len(df_5m) > 1 else df_5m
            else:
                # OKX 最新一根可能未收盘，去掉最后一根更稳妥
                closed = df_5m.iloc[:-1] if len(df_5m) > 1 else df_5m
            hist_bars = _df_to_tv_bars(closed)
        except Exception as e:
            logger.warning("拉取官方 5m 失败，将仅用 1m 聚合: %s", e)

        live_bar = _synthesize_current_5m(candles_1m)

        # 合并：若历史最后一根 time == 当前 5m 起点，用 live 覆盖；否则追加
        bars = list(hist_bars)
        if live_bar is not None:
            if bars and bars[-1]["time"] == live_bar["time"]:
                bars[-1] = {k: v for k, v in live_bar.items() if k != "forming"}
            elif not bars or bars[-1]["time"] < live_bar["time"]:
                bars.append({k: v for k, v in live_bar.items() if k != "forming"})

        return {
            "bars": bars,
            "live": live_bar,
            "interval": "5m",
        }

    def run(self, period: str = "15m", include_taker: bool = False) -> Dict[str, Any]:
        period = period if period in PERIOD_MINUTES else "15m"

        snap = self.fetcher.fetch(candle_limit=360, include_taker=include_taker)
        candles = snap.candles_1m

        factor_pred = self.factor.predict(candles)
        stat_pred = self.stat.predict(candles)
        state = self._period_state(candles, period)
        klines = self._build_klines_5m(candles, hist_limit=120)

        return {
            "ok": True,
            "period": period,
            "state": state,
            "factor": factor_pred.to_dict(),
            "stat": stat_pred.to_dict(),
            "klines_5m": klines,
            "bin_sample_count": self.stat.last_bin_count,
            "candles_n": len(candles),
        }
