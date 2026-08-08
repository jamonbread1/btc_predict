"""
OKX 行情同步引擎
- 损坏的 SQLite 自动备份并重建
- DB 不可用时仍返回 API 最新 K 线，避免主盘退化为合成单柱
"""
from __future__ import annotations

import shutil
import time
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from src.utils.logger import get_logger
from src.utils.time_utils import to_naive_utc

log = get_logger("data.live_fetcher")
okx_log = get_logger("okx")

DEFAULT_HISTORY_START = datetime(2019, 12, 16, 6, 0, 0, tzinfo=timezone.utc)


class LiveCandleFetcher:
    BASE_URLS = ["https://www.okx.com", "https://aws.okx.com"]
    CANDLES_PATH = "/api/v5/market/candles"
    HISTORY_CANDLES_PATH = "/api/v5/market/history-candles"

    def __init__(
        self,
        target_symbol: str = "BTC-USDT-SWAP",
        timeframe: str = "5m",
        save_path: str = "data/raw/BTC-USDT-SWAP_5m.csv",
        db_path: str = "okx_history/bars.db",
    ):
        self.symbol = target_symbol
        self.timeframe = timeframe
        self.save_path = Path(save_path)
        self.db_path = Path(db_path)
        self.okx_bar_map = {
            "1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
            "1H": "1H", "4H": "4H", "1D": "1D",
        }
        self._ensure_db_schema()

    def _db_is_healthy(self) -> bool:
        if not self.db_path.exists():
            return True
        try:
            with sqlite3.connect(str(self.db_path), timeout=5.0) as conn:
                row = conn.execute("PRAGMA integrity_check").fetchone()
                if not row or str(row[0]).lower() != "ok":
                    log.error("PRAGMA integrity_check = %s", row)
                    return False
                conn.execute("SELECT name FROM sqlite_master LIMIT 1")
            return True
        except Exception as e:
            log.error("DB integrity check failed: %s", e)
            return False

    def _recover_malformed_db(self) -> None:
        if not self.db_path.exists():
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        bak = self.db_path.with_suffix(f".malformed.{ts}.bak")
        try:
            shutil.move(str(self.db_path), str(bak))
            log.warning("malformed DB moved to %s — recreate empty schema", bak)
        except Exception as e:
            log.error("cannot backup malformed DB: %s", e)
            try:
                self.db_path.unlink(missing_ok=True)
            except Exception:
                pass

    def _ensure_db_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists() and not self._db_is_healthy():
            self._recover_malformed_db()

        q_ohlcv = """
        CREATE TABLE IF NOT EXISTS ohlcv (
            symbol TEXT NOT NULL, bar TEXT NOT NULL, ts INTEGER NOT NULL,
            open REAL, high REAL, low REAL, close REAL,
            vol REAL, buy_vol REAL, sell_vol REAL, cvd REAL,
            PRIMARY KEY (symbol, bar, ts)
        );"""
        q_meta = """
        CREATE TABLE IF NOT EXISTS meta (
            symbol TEXT NOT NULL, bar TEXT NOT NULL,
            n_bars INTEGER, ts_min INTEGER, ts_max INTEGER, built_at TEXT,
            PRIMARY KEY (symbol, bar)
        );"""
        q_funding = """
        CREATE TABLE IF NOT EXISTS funding (
            symbol TEXT NOT NULL, ts INTEGER NOT NULL, rate REAL,
            PRIMARY KEY (symbol, ts)
        );"""
        try:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                c = conn.cursor()
                c.execute(q_ohlcv)
                c.execute(q_meta)
                c.execute(q_funding)
                conn.commit()
        except sqlite3.DatabaseError as e:
            log.exception("schema init failed: %s — recover", e)
            self._recover_malformed_db()
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                c = conn.cursor()
                c.execute(q_ohlcv)
                c.execute(q_meta)
                c.execute(q_funding)
                conn.commit()
        except Exception as e:
            log.exception("schema init failed: %s", e)

    def _request_okx(self, path: str, params: Dict[str, Any], timeout: int = 8, retries: int = 3) -> Optional[List[Any]]:
        headers = {"User-Agent": "btc-predict/1.0 (+research)"}
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            for base in self.BASE_URLS:
                url = f"{base}{path}"
                try:
                    resp = requests.get(url, params=params, headers=headers, timeout=timeout)
                    if resp.status_code == 200:
                        body = resp.json()
                        if body.get("code") == "0" and "data" in body:
                            return body["data"]
                        okx_log.warning("OKX code=%s msg=%s", body.get("code"), body.get("msg"))
                    else:
                        okx_log.warning("HTTP %s %s", resp.status_code, resp.text[:200])
                except Exception as e:
                    last_err = e
                    okx_log.warning("request error %s: %s", url, e)
            time.sleep(0.25 * attempt)
        if last_err:
            log.error("OKX request exhausted path=%s err=%s", path, last_err)
        return None

    def fetch_latest_okx_candles(self, limit: int = 120) -> Optional[pd.DataFrame]:
        bar = self.okx_bar_map.get(self.timeframe, "5m")
        params = {"instId": self.symbol, "bar": bar, "limit": str(min(limit, 300))}
        rows = self._request_okx(self.CANDLES_PATH, params)
        if rows:
            df = self._rows_to_dataframe(rows)
            log.info("fetched latest candles n=%s range=%s → %s", len(df), df["timestamp"].min(), df["timestamp"].max())
            return df
        log.warning("fetch_latest_okx_candles returned empty")
        return None

    def ensure_history(self, start_dt: Optional[datetime] = None, rate_limit_s: float = 0.12, progress_every: int = 20) -> int:
        self._ensure_db_schema()
        target = start_dt or DEFAULT_HISTORY_START
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        target_ts = int(target.timestamp())
        min_ts = self._get_db_min_timestamp()
        max_ts = self._get_db_max_timestamp()
        if min_ts is not None and min_ts <= target_ts:
            log.info("history already covers target min=%s", min_ts)
            return 0
        cursor_ms = (min_ts * 1000) if (min_ts and min_ts > 1_000_000_000) else int(time.time() * 1000)
        bar = self.okx_bar_map.get(self.timeframe, "5m")
        total_inserted = 0
        page = 0
        while True:
            page += 1
            rows = self._request_okx(self.HISTORY_CANDLES_PATH, {
                "instId": self.symbol, "bar": bar, "limit": "100", "after": str(cursor_ms),
            }, timeout=10)
            if not rows:
                break
            df_page = self._rows_to_dataframe(rows)
            if df_page.empty:
                break
            total_inserted += self._store_dataframe_to_db(df_page)
            oldest_ts = int(pd.to_datetime(df_page["timestamp"].min()).timestamp())
            cursor_ms = oldest_ts * 1000
            if page % progress_every == 0:
                log.info("backfill page=%s total=%s oldest=%s", page, total_inserted, oldest_ts)
            if oldest_ts <= target_ts or page >= 50_000:
                break
            time.sleep(rate_limit_s)
        self._sync_meta_table()
        return total_inserted

    def backfill_earlier_history_okx(self, max_pages: int = 5, after_ms: Optional[int] = None) -> int:
        if max_pages is None or max_pages >= 10_000:
            return self.ensure_history()
        self._ensure_db_schema()
        bar = self.okx_bar_map.get(self.timeframe, "5m")
        if after_ms is None:
            min_ts = self._get_db_min_timestamp()
            after_ms = int(min_ts) * 1000 if (min_ts and min_ts > 1_000_000_000) else int(time.time() * 1000)
        total_inserted = 0
        curr_after = after_ms
        for _ in range(1, max_pages + 1):
            rows = self._request_okx(self.HISTORY_CANDLES_PATH, {
                "instId": self.symbol, "bar": bar, "limit": "100", "after": str(curr_after),
            }, timeout=10)
            if not rows:
                break
            df_page = self._rows_to_dataframe(rows)
            if df_page.empty:
                break
            total_inserted += self._store_dataframe_to_db(df_page)
            curr_after = int(pd.to_datetime(df_page["timestamp"].min()).timestamp()) * 1000
            time.sleep(0.12)
        self._sync_meta_table()
        return total_inserted

    def _get_db_min_timestamp(self) -> Optional[int]:
        if not self.db_path.exists():
            return None
        try:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                row = conn.execute(
                    "SELECT MIN(ts) FROM ohlcv WHERE symbol=? AND bar=?", (self.symbol, self.timeframe)
                ).fetchone()
                if row and row[0] is not None:
                    return int(row[0])
        except Exception as e:
            log.warning("_get_db_min_timestamp: %s", e)
        return None

    def _get_db_max_timestamp(self) -> Optional[int]:
        if not self.db_path.exists():
            return None
        try:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                row = conn.execute(
                    "SELECT MAX(ts) FROM ohlcv WHERE symbol=? AND bar=?", (self.symbol, self.timeframe)
                ).fetchone()
                if row and row[0] is not None:
                    return int(row[0])
        except Exception as e:
            log.warning("_get_db_max_timestamp: %s", e)
        return None

    def _rows_to_dataframe(self, rows: List[Any]) -> pd.DataFrame:
        records = []
        for r in rows:
            ts_ms = int(r[0])
            records.append({
                "timestamp": to_naive_utc(pd.to_datetime(ts_ms, unit="ms", utc=True)),
                "open": float(r[1]), "high": float(r[2]), "low": float(r[3]),
                "close": float(r[4]), "volume": float(r[5]), "ts_s": ts_ms // 1000,
            })
        df = pd.DataFrame(records)
        if df.empty:
            return df
        df["timestamp"] = to_naive_utc(df["timestamp"])
        return df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)

    def _store_dataframe_to_db(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        records_db = []
        for _, row in df.iterrows():
            records_db.append((
                self.symbol, self.timeframe, int(row["ts_s"]),
                float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]),
                float(row["volume"]), 0.0, 0.0, 0.0,
            ))
        try:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                before = conn.total_changes
                conn.executemany(
                    """INSERT OR IGNORE INTO ohlcv
                    (symbol, bar, ts, open, high, low, close, vol, buy_vol, sell_vol, cvd)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    records_db,
                )
                conn.commit()
                return max(conn.total_changes - before, 0)
        except sqlite3.DatabaseError as e:
            log.exception("store ohlcv failed: %s — recover DB", e)
            try:
                self._recover_malformed_db()
                self._ensure_db_schema()
            except Exception:
                pass
            return 0
        except Exception as e:
            log.exception("store ohlcv failed: %s", e)
            return 0

    def _sync_meta_table(self) -> None:
        if not self.db_path.exists():
            return
        try:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                row = conn.execute(
                    "SELECT COUNT(*), MIN(ts), MAX(ts) FROM ohlcv WHERE symbol=? AND bar=?",
                    (self.symbol, self.timeframe),
                ).fetchone()
                if row and row[0] and row[0] > 0:
                    cnt, ts_min, ts_max = int(row[0]), int(row[1]), int(row[2])
                    conn.execute(
                        """INSERT OR REPLACE INTO meta (symbol, bar, n_bars, ts_min, ts_max, built_at)
                        VALUES (?, ?, ?, ?, ?, ?)""",
                        (self.symbol, self.timeframe, cnt, ts_min, ts_max, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    )
                    conn.commit()
        except Exception as e:
            log.exception("meta sync failed: %s", e)

    def update_and_merge_to_local(self, latest_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """DB 损坏时仍返回 API 数据，避免主盘合成单柱。"""
        self._ensure_db_schema()
        latest_df = self.fetch_latest_okx_candles(limit=120)
        if latest_df is not None and not latest_df.empty:
            try:
                n = self._store_dataframe_to_db(latest_df)
                log.debug("merged latest into db new_rows=%s", n)
                self._sync_meta_table()
            except Exception as e:
                log.warning("store latest failed (still use API frame): %s", e)

        try:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                df_db = pd.read_sql_query(
                    "SELECT ts, open, high, low, close, vol AS volume, buy_vol, sell_vol, cvd "
                    "FROM ohlcv WHERE symbol=? AND bar=? ORDER BY ts ASC",
                    conn, params=(self.symbol, self.timeframe),
                )
            if not df_db.empty:
                df_db["timestamp"] = to_naive_utc(pd.to_datetime(df_db["ts"], unit="s", utc=True))
                return df_db.drop(columns=["ts"], errors="ignore")
        except Exception as e:
            log.warning("read full ohlcv failed: %s", e)

        if latest_df is not None and not latest_df.empty:
            log.warning("serving in-memory OKX candles (DB unavailable), n=%s", len(latest_df))
            return latest_df.copy()

        if self.save_path.exists():
            try:
                return pd.read_csv(self.save_path)
            except Exception:
                pass
        return self._simulate_live_tick_extension()

    def _simulate_live_tick_extension(self) -> pd.DataFrame:
        log.warning("no DB/CSV data — synthetic single bar fallback")
        now_ts = pd.Timestamp.now(tz="UTC").floor("5min").tz_localize(None)
        df_new = pd.DataFrame([{
            "timestamp": now_ts, "open": 65000.0, "high": 65100.0,
            "low": 64900.0, "close": 65050.0, "volume": 100.0,
        }])
        df_new["timestamp"] = to_naive_utc(df_new["timestamp"])
        return df_new
