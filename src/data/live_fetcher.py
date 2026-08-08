"""OKX 5m 行情同步 → SQLite ohlcv（结构与旧版兼容）。"""
from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests

from src.utils.logger import get_logger

log = get_logger("data.live_fetcher")


class LiveCandleFetcher:
    BASE = "https://www.okx.com"
    CANDLES = "/api/v5/market/candles"
    HISTORY = "/api/v5/market/history-candles"

    def __init__(self, symbol: str = "BTC-USDT-SWAP", timeframe: str = "5m", db_path: str = "okx_history/bars.db"):
        self.symbol = symbol
        self.timeframe = timeframe
        self.db_path = Path(db_path)
        self._http = requests.Session()
        self._http.headers.update({"User-Agent": "btc-predict-v2/2.0"})
        self._ensure_schema()

    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(str(self.db_path), timeout=15.0)

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ohlcv (
                    symbol TEXT NOT NULL, bar TEXT NOT NULL, ts TEXT NOT NULL,
                    open REAL, high REAL, low REAL, close REAL,
                    vol REAL, buy_vol REAL, sell_vol REAL, cvd REAL,
                    PRIMARY KEY (symbol, bar, ts)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS meta (
                    symbol TEXT NOT NULL, bar TEXT NOT NULL,
                    n_bars INTEGER, ts_min TEXT, ts_max TEXT, updated_at TEXT,
                    PRIMARY KEY (symbol, bar)
                )
            """)
            conn.commit()

    def _fetch_page(self, path: str, after: Optional[str] = None, limit: int = 300) -> List[list]:
        params = {"instId": self.symbol, "bar": self.timeframe, "limit": str(limit)}
        if after:
            params["after"] = after
        r = self._http.get(self.BASE + path, params=params, timeout=20)
        r.raise_for_status()
        body = r.json()
        if str(body.get("code")) != "0":
            raise RuntimeError(f"OKX error: {body}")
        return body.get("data") or []

    @staticmethod
    def _rows_to_df(raw: List[list]) -> pd.DataFrame:
        if not raw:
            return pd.DataFrame()
        rows = []
        for x in raw:
            ts_ms = int(x[0])
            ts = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            rows.append({"ts": ts, "open": float(x[1]), "high": float(x[2]), "low": float(x[3]),
                         "close": float(x[4]), "vol": float(x[5]), "buy_vol": 0.0, "sell_vol": 0.0, "cvd": 0.0})
        return pd.DataFrame(rows).sort_values("ts").drop_duplicates("ts", keep="last")

    def _upsert(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        with self._connect() as conn:
            for _, r in df.iterrows():
                conn.execute(
                    "INSERT OR IGNORE INTO ohlcv (symbol, bar, ts, open, high, low, close, vol, buy_vol, sell_vol, cvd) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (self.symbol, self.timeframe, r["ts"], float(r["open"]), float(r["high"]), float(r["low"]),
                     float(r["close"]), float(r["vol"]), 0.0, 0.0, 0.0),
                )
            row = conn.execute("SELECT COUNT(*), MIN(ts), MAX(ts) FROM ohlcv WHERE symbol=? AND bar=?",
                               (self.symbol, self.timeframe)).fetchone()
            conn.execute(
                "INSERT OR REPLACE INTO meta (symbol, bar, n_bars, ts_min, ts_max, updated_at) VALUES (?,?,?,?,?,?)",
                (self.symbol, self.timeframe, int(row[0] or 0), row[1], row[2],
                 datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.commit()
        return len(df)

    def fetch_latest(self, limit: int = 300) -> pd.DataFrame:
        return self._rows_to_df(self._fetch_page(self.CANDLES, limit=limit))

    def fill_recent_pages(self, pages: int = 4) -> int:
        total, after = 0, None
        for _ in range(pages):
            raw = self._fetch_page(self.HISTORY, after=after, limit=100)
            if not raw:
                break
            df = self._rows_to_df(raw)
            total += self._upsert(df)
            after = str(int(pd.to_datetime(df["ts"].min(), utc=True).timestamp() * 1000))
            time.sleep(0.15)
        return total

    def update_and_merge_to_local(self) -> pd.DataFrame:
        self._upsert(self.fetch_latest(300))
        try:
            self.fill_recent_pages(4)
        except Exception as e:
            log.warning("fill_recent_pages: %s", e)
        from src.data.loader import DataLoader
        return DataLoader().load()
