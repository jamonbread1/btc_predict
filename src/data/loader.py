"""从 SQLite ohlcv 表读取 5m K 线（结构与旧版兼容）。"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import get_config
from src.utils.time_utils import to_naive_utc


class DataLoader:
    def __init__(self, config=None):
        self.config = config or get_config()
        data_cfg = self.config.get_section("data")
        raw = Path(data_cfg.get("db_path", "okx_history/bars.db"))
        root = Path(__file__).resolve().parents[2]
        self.db_path = raw if raw.is_absolute() else (root / raw).resolve()
        if not self.db_path.exists():
            alt = Path.cwd() / raw
            if alt.exists():
                self.db_path = alt.resolve()
        self.symbol = data_cfg.get("target_symbol", "BTC-USDT-SWAP")
        self.bar = data_cfg.get("main_timeframe", "5m")

    def load(self, symbol: Optional[str] = None, bar: Optional[str] = None, limit: Optional[int] = None) -> pd.DataFrame:
        symbol = symbol or self.symbol
        bar = bar or self.bar
        if not self.db_path.exists():
            return pd.DataFrame()
        q = """
        SELECT ts, open, high, low, close, vol AS volume,
               COALESCE(buy_vol, 0) AS buy_vol,
               COALESCE(sell_vol, 0) AS sell_vol,
               COALESCE(cvd, 0) AS cvd
        FROM ohlcv WHERE symbol = ? AND bar = ? ORDER BY ts ASC
        """
        if limit:
            q += f" LIMIT {int(limit)}"
        try:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                df = pd.read_sql_query(q, conn, params=(symbol, bar))
        except Exception:
            return pd.DataFrame()
        if df.empty:
            return df
        df["timestamp"] = to_naive_utc(df["ts"])
        df = df.dropna(subset=["timestamp"])
        min_ok = pd.Timestamp("2017-01-01")
        max_ok = pd.Timestamp("2035-01-01")
        df = df[(df["timestamp"] >= min_ok) & (df["timestamp"] <= max_ok)]
        df = df.drop(columns=["ts"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        return df.reset_index(drop=True)
