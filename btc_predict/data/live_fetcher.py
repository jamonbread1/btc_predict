"""Live data fetcher with fixed OKX paths and graceful degradation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from btc_predict.okx import OKXClient

logger = logging.getLogger("btc_predict.data.live_fetcher")


@dataclass
class LiveSnapshot:
    ts: datetime
    candles_1m: pd.DataFrame
    ticker: Dict[str, Any]
    taker_volume: Optional[List[List[str]]] = None
    contract_taker_volume: Optional[List[List[str]]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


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
    df = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
    return df


class LiveFetcher:
    """Fetch 1m candles + optional taker volume with robust error handling."""

    def __init__(
        self,
        inst_id: str = "BTC-USDT",
        swap_inst_id: str = "BTC-USDT-SWAP",
        client: Optional[OKXClient] = None,
    ) -> None:
        self.inst_id = inst_id
        self.swap_inst_id = swap_inst_id
        self.client = client or OKXClient()

    def fetch(
        self,
        candle_limit: int = 120,
        include_taker: bool = True,
    ) -> LiveSnapshot:
        now = datetime.now(timezone.utc)

        try:
            raw_candles = self.client.get_candles(
                inst_id=self.inst_id, bar="1m", limit=candle_limit
            )
            candles_df = _candles_to_df(raw_candles)
        except Exception as e:
            logger.error("Failed to fetch candles: %s", e)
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
                logger.error(
                    "OKX request exhausted path=/api/v5/rubik/stat/taker-volume err=%s",
                    e,
                )

            try:
                contract_taker = self.client.get_contract_taker_volume(
                    inst_id=self.swap_inst_id, period="5m"
                )
            except Exception as e:
                logger.warning(
                    "Contract taker-volume failed (non-fatal): %s", e
                )

        return LiveSnapshot(
            ts=now,
            candles_1m=candles_df,
            ticker=ticker,
            taker_volume=taker_vol,
            contract_taker_volume=contract_taker,
        )
