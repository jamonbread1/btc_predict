"""Live data fetcher：官方 1m + 本地 okx_history 拼接，供统计/因子长窗口。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from okx import OKXClient
from util.cache import get_candles_cache

logger = logging.getLogger("data.live_fetcher")


@dataclass
class LiveSnapshot:
    ts: datetime
    candles_1m: pd.DataFrame
    ticker: Dict[str, Any]
    taker_volume: Optional[List[List[str]]] = None
    contract_taker_volume: Optional[List[List[str]]] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    from_cache: bool = False


def _candles_to_df(raw: List[List[str]]) -> pd.DataFrame:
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


def _df_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    out = []
    for _, row in df.iterrows():
        out.append(
            {
                "ts": int(pd.Timestamp(row["ts"]).timestamp() * 1000),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "vol": float(row["vol"]),
                "confirm": int(row.get("confirm", 1)),
            }
        )
    return out


def _records_to_df(records: List[Dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "vol", "confirm"])
    rows = []
    for r in records:
        rows.append(
            {
                "ts": pd.to_datetime(int(r["ts"]), unit="ms", utc=True),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "vol": float(r["vol"]),
                "confirm": int(r.get("confirm", 1)),
            }
        )
    return pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "vol", "confirm"])
    out = df.copy()
    if "vol" not in out.columns and "volume" in out.columns:
        out["vol"] = out["volume"]
    if "confirm" not in out.columns:
        out["confirm"] = 1
    if not pd.api.types.is_datetime64_any_dtype(out["ts"]):
        out["ts"] = pd.to_datetime(out["ts"], utc=True)
    elif getattr(out["ts"].dtype, "tz", None) is None:
        out["ts"] = pd.to_datetime(out["ts"], utc=True)
    cols = ["ts", "open", "high", "low", "close", "vol", "confirm"]
    for c in cols:
        if c not in out.columns:
            out[c] = 0 if c != "ts" else pd.NaT
    return out[cols].sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)


def merge_local_history(
    live: pd.DataFrame,
    *,
    symbol: str = "BTC-USDT-SWAP",
    bar: str = "1m",
    hist_limit: int = 2000,
) -> pd.DataFrame:
    """本地历史 + 实时尾部：去重按 ts，实时覆盖同戳。"""
    live_n = _normalize_ohlcv(live)
    try:
        from data.history_store import load_ohlcv

        local = load_ohlcv(symbol=symbol, bar=bar, limit=hist_limit)
        if local is None or local.empty:
            # 尝试 5m 再降采样不够，仅返回 live
            if bar == "1m":
                local5 = load_ohlcv(symbol=symbol, bar="5m", limit=max(400, hist_limit // 5))
                if local5 is not None and not local5.empty:
                    # 5m 无法替代 1m 精度，但仍可拉长统计窗口：直接用 5m 当序列
                    local = local5
                    logger.info("no 1m local; using 5m local n=%d for extended window", len(local))
            if local is None or local.empty:
                return live_n
        local_n = _normalize_ohlcv(local)
        if live_n.empty:
            return local_n.tail(hist_limit).reset_index(drop=True)
        merged = pd.concat([local_n, live_n], ignore_index=True)
        merged = (
            merged.sort_values("ts")
            .drop_duplicates("ts", keep="last")
            .reset_index(drop=True)
        )
        # 保留足够历史 + 全部 live 尾部
        if len(merged) > hist_limit + 50:
            merged = merged.iloc[-(hist_limit + 50) :].reset_index(drop=True)
        logger.info(
            "merged local+live bar=%s n=%d local=%d live=%d range=%s→%s",
            bar,
            len(merged),
            len(local_n),
            len(live_n),
            merged["ts"].iloc[0],
            merged["ts"].iloc[-1],
        )
        return merged
    except Exception as e:
        logger.warning("merge local history failed: %s", e)
        return live_n


class LiveFetcher:
    def __init__(
        self,
        inst_id: str = "BTC-USDT",
        swap_inst_id: str = "BTC-USDT-SWAP",
        client: Optional[OKXClient] = None,
        candle_ttl: float = 12.0,
        hist_limit: int = 2000,
    ) -> None:
        self.inst_id = inst_id
        self.swap_inst_id = swap_inst_id
        self.client = client or OKXClient()
        self.candle_ttl = candle_ttl
        self.hist_limit = hist_limit
        self._cache = get_candles_cache()

    def fetch(
        self,
        candle_limit: int = 120,
        include_taker: bool = True,
        use_cache: bool = True,
        merge_history: bool = True,
    ) -> LiveSnapshot:
        now = datetime.now(timezone.utc)
        cache_key = f"1m:{self.inst_id}:{candle_limit}"
        from_cache = False
        candles_df: Optional[pd.DataFrame] = None

        if use_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                candles_df = _records_to_df(cached)
                from_cache = True

        if candles_df is None:
            try:
                raw_candles = self.client.get_candles(
                    inst_id=self.inst_id, bar="1m", limit=candle_limit
                )
                candles_df = _candles_to_df(raw_candles)
                self._cache.set(cache_key, _df_to_records(candles_df), ttl=self.candle_ttl)
            except Exception as e:
                logger.error("Failed to fetch candles: %s", e)
                stale = self._cache.get(cache_key)
                if stale is not None:
                    candles_df = _records_to_df(stale)
                    from_cache = True
                else:
                    try:
                        from data.history_store import load_ohlcv

                        local = load_ohlcv(
                            symbol=self.swap_inst_id, bar="1m", limit=max(candle_limit, 300)
                        )
                        if local is not None and not local.empty:
                            candles_df = _normalize_ohlcv(local)
                            from_cache = True
                            logger.warning("using local 1m db fallback n=%d", len(candles_df))
                        else:
                            raise
                    except Exception:
                        raise

        candles_df = _normalize_ohlcv(candles_df)
        extra: Dict[str, Any] = {"live_n": len(candles_df)}

        if merge_history:
            # 合并缓存：避免每请求扫全库
            mkey = f"merged1m:{self.swap_inst_id}:{self.hist_limit}"
            merged_cached = self._cache.get(mkey) if use_cache else None
            if merged_cached is not None and from_cache:
                # 仅刷新尾部：用新 live 覆盖
                base = _records_to_df(merged_cached)
                candles_df = (
                    pd.concat([base, candles_df], ignore_index=True)
                    .sort_values("ts")
                    .drop_duplicates("ts", keep="last")
                    .tail(self.hist_limit + 50)
                    .reset_index(drop=True)
                )
            else:
                candles_df = merge_local_history(
                    candles_df,
                    symbol=self.swap_inst_id,
                    bar="1m",
                    hist_limit=self.hist_limit,
                )
                try:
                    self._cache.set(mkey, _df_to_records(candles_df), ttl=60.0)
                except Exception:
                    pass
            extra["merged_n"] = len(candles_df)
            extra["hist_limit"] = self.hist_limit

        ticker: Dict[str, Any] = {}
        try:
            ticker = self.client.get_ticker(self.inst_id)
        except Exception as e:
            logger.warning("Ticker fetch failed: %s", e)

        return LiveSnapshot(
            ts=now,
            candles_1m=candles_df,
            ticker=ticker,
            from_cache=from_cache,
            extra=extra,
        )
