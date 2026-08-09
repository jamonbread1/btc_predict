"""Live data fetcher with fixed OKX paths, graceful degradation, candle cache."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from btc_predict.okx import OKXClient
from btc_predict.util.cache import get_candles_cache

logger = logging.getLogger("btc_predict.data.live_fetcher")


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
        return pd.DataFrame(
            columns=["ts", "open", "high", "low", "close", "vol", "confirm"]
        )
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


class LiveFetcher:
    def __init__(
        self,
        inst_id: str = "BTC-USDT",
        swap_inst_id: str = "BTC-USDT-SWAP",
        client: Optional[OKXClient] = None,
        candle_ttl: float = 12.0,
    ) -> None:
        self.inst_id = inst_id
        self.swap_inst_id = swap_inst_id
        self.client = client or OKXClient()
        self.candle_ttl = candle_ttl
        self._cache = get_candles_cache()

    def fetch(
        self,
        candle_limit: int = 120,
        include_taker: bool = True,
        use_cache: bool = True,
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
                logger.debug("1m candles cache hit n=%d", len(candles_df))

        if candles_df is None:
            try:
                raw_candles = self.client.get_candles(
                    inst_id=self.inst_id, bar="1m", limit=candle_limit
                )
                candles_df = _candles_to_df(raw_candles)
                self._cache.set(
                    cache_key, _df_to_records(candles_df), ttl=self.candle_ttl
                )
            except Exception as e:
                logger.error("Failed to fetch candles: %s", e)
                # 尝试更旧的磁盘缓存
                stale = self._cache.get(cache_key)
                if stale is not None:
                    candles_df = _records_to_df(stale)
                    from_cache = True
                    logger.warning("using stale candle cache")
                else:
                    raise

        ticker: Dict[str, Any] = {}
        try:
            ticker = self.client.get_ticker(self.inst_id)
        except Exception as e:
            logger.warning("Ticker fetch failed (non-fatal): %s", e)

        taker_vol = None
        contract_taker = None
        if include_taker:
            try:
                taker_vol = self.client.get_taker_volume(
                    ccy="BTC", inst_type="CONTRACTS", period="5m"
                )
            except Exception as e:
                logger.error("taker-volume err=%s", e)
            try:
                contract_taker = self.client.get_contract_taker_volume(
                    inst_id=self.swap_inst_id, period="5m"
                )
            except Exception as e:
                logger.warning("Contract taker-volume failed: %s", e)

        return LiveSnapshot(
            ts=now,
            candles_1m=candles_df,
            ticker=ticker,
            taker_volume=taker_vol,
            contract_taker_volume=contract_taker,
            from_cache=from_cache,
        )
