"""
OKX 行情同步引擎。
- 损坏/被锁的 SQLite 自动切换到备用路径，绝不拖垮进程
- DB 不可用时仍用 REST 最新 K 线驱动主盘
- 历史回填：Session 复用 + WAL 批量写 + 默认 30ms 间隔
"""
from __future__ import annotations

import shutil
import time
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

    def __init__(self, target_symbol: str = "BTC-USDT-SWAP", timeframe: str = "5m",
                 save_path: str = "data/raw/BTC-USDT-SWAP_5m.csv", db_path: str = "okx_history/bars.db"):
        self.symbol = target_symbol
        self.timeframe = timeframe
        self.save_path = Path(save_path)
        self.db_path = Path(db_path)
        self.db_available = False
        self.okx_bar_map = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1H": "1H", "4H": "4H", "1D": "1D"}
        self._http = requests.Session()
        self._http.headers.update({"User-Agent": "btc-predict/1.1 (+research)"})
        try:
            self._ensure_db_schema()
        except Exception as e:
            log.error("DB init soft-fail (API-only mode): %s", e)
            self.db_available = False

    def _connect(self, timeout: float = 10.0):
        return sqlite3.connect(str(self.db_path), timeout=timeout)

    def _db_is_healthy(self) -> bool:
        if not self.db_path.exists():
            return True
        try:
            with self._connect(timeout=3.0) as conn:
                row = conn.execute("PRAGMA integrity_check").fetchone()
                if not row or str(row[0]).lower() != "ok":
                    log.error("PRAGMA integrity_check = %s", row)
                    return False
                conn.execute("SELECT name FROM sqlite_master LIMIT 1")
            return True
        except Exception as e:
            log.error("DB integrity check failed: %s", e)
            return False

    def _switch_to_fresh_db(self, reason: str) -> None:
        parent = self.db_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self.db_path.exists():
            bak = parent / f"{self.db_path.stem}.malformed.{ts}.bak"
            try:
                shutil.move(str(self.db_path), str(bak))
                log.warning("malformed DB moved → %s (%s)", bak, reason)
                return
            except Exception as e:
                log.error("cannot move malformed DB (locked?): %s", e)
            try:
                self.db_path.unlink(missing_ok=True)
                log.warning("malformed DB unlinked (%s)", reason)
                return
            except Exception as e:
                log.error("cannot unlink malformed DB: %s", e)
        alt = parent / f"bars_recovered_{ts}.db"
        log.warning("DB locked/malformed — switching path %s → %s", self.db_path, alt)
        self.db_path = alt

    def _create_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            c = conn.cursor()
            c.execute("""CREATE TABLE IF NOT EXISTS ohlcv (
                symbol TEXT NOT NULL, bar TEXT NOT NULL, ts INTEGER NOT NULL,
                open REAL, high REAL, low REAL, close REAL,
                vol REAL, buy_vol REAL, sell_vol REAL, cvd REAL,
                PRIMARY KEY (symbol, bar, ts));""")
            c.execute("""CREATE TABLE IF NOT EXISTS meta (
                symbol TEXT NOT NULL, bar TEXT NOT NULL,
                n_bars INTEGER, ts_min INTEGER, ts_max INTEGER, built_at TEXT,
                PRIMARY KEY (symbol, bar));""")
            c.execute("""CREATE TABLE IF NOT EXISTS funding (
                symbol TEXT NOT NULL, ts INTEGER NOT NULL, rate REAL,
                PRIMARY KEY (symbol, ts));""")
            conn.commit()
        self.db_available = True

    def _ensure_db_schema(self) -> None:
        try:
            if self.db_path.exists() and not self._db_is_healthy():
                self._switch_to_fresh_db("integrity_fail")
            self._create_schema()
        except sqlite3.DatabaseError as e:
            log.error("schema create failed: %s — switch path", e)
            self._switch_to_fresh_db(str(e))
            try:
                self._create_schema()
            except Exception as e2:
                log.error("schema still failed after switch: %s", e2)
                self.db_available = False
        except Exception as e:
            log.error("schema init error: %s", e)
            self.db_available = False

    def _request_okx(self, path: str, params: Dict[str, Any], timeout: int = 8, retries: int = 3) -> Optional[List[Any]]:
        last_err: Optional[Exception] = None
        sess = getattr(self, "_http", None) or requests
        for attempt in range(1, retries + 1):
            for base in self.BASE_URLS:
                url = f"{base}{path}"
                try:
                    resp = sess.get(url, params=params, timeout=timeout)
                    if resp.status_code == 200:
                        body = resp.json()
                        if body.get("code") == "0" and "data" in body:
                            return body["data"]
                        okx_log.warning("OKX code=%s msg=%s", body.get("code"), body.get("msg"))
                    elif resp.status_code == 429:
                        time.sleep(0.4 * attempt)
                    else:
                        okx_log.warning("HTTP %s %s", resp.status_code, resp.text[:200])
                except Exception as e:
                    last_err = e
                    okx_log.warning("request error %s: %s", url, e)
            time.sleep(0.15 * attempt)
        if last_err:
            log.error("OKX request exhausted path=%s err=%s", path, last_err)
        return None

    def fetch_latest_okx_candles(self, limit: int = 120) -> Optional[pd.DataFrame]:
        bar = self.okx_bar_map.get(self.timeframe, "5m")
        rows = self._request_okx(self.CANDLES_PATH, {"instId": self.symbol, "bar": bar, "limit": str(min(limit, 300))})
        if rows:
            df = self._rows_to_dataframe(rows)
            log.info("fetched latest candles n=%s range=%s → %s", len(df), df["timestamp"].min(), df["timestamp"].max())
            return df
        log.warning("fetch_latest_okx_candles returned empty")
        return None

    def ensure_history(self, start_dt: Optional[datetime] = None, rate_limit_s: float = 0.03, progress_every: int = 50) -> int:
        """回填至 start_dt（默认 2019-12-16）。OKX 单页最多 100 根，after 游标必须串行。"""
        self._ensure_db_schema()
        if not self.db_available:
            log.error("ensure_history aborted: DB unavailable")
            return 0
        target = start_dt or DEFAULT_HISTORY_START
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        target_ts = int(target.timestamp())
        min_ts = self._get_db_min_timestamp()
        if min_ts is not None and min_ts <= target_ts:
            log.info("history already covers target | min=%s target=%s",
                     datetime.utcfromtimestamp(min_ts).strftime("%Y-%m-%d"), target.strftime("%Y-%m-%d"))
            return 0
        cursor_ms = (min_ts * 1000) if (min_ts and min_ts > 1_000_000_000) else int(time.time() * 1000)
        bar = self.okx_bar_map.get(self.timeframe, "5m")
        total_inserted = 0
        page = 0
        t0 = time.time()
        conn = self._connect(timeout=60.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("PRAGMA cache_size=-64000")
            while True:
                page += 1
                rows = self._request_okx(
                    self.HISTORY_CANDLES_PATH,
                    {"instId": self.symbol, "bar": bar, "limit": "100", "after": str(cursor_ms)},
                    timeout=12, retries=2,
                )
                if not rows:
                    log.info("history page %s empty — stop", page)
                    break
                inserted, oldest_ts = self._store_okx_rows_conn(conn, rows)
                total_inserted += inserted
                if oldest_ts is None:
                    break
                cursor_ms = oldest_ts * 1000
                if page % progress_every == 0:
                    elapsed = max(time.time() - t0, 1e-6)
                    pps = page / elapsed
                    remaining_est = max(oldest_ts - target_ts, 0) / 300.0 / 100.0
                    eta_min = (remaining_est / max(pps, 0.01)) / 60.0
                    log.info(
                        "backfill page=%s total=%s oldest=%s (%.1f page/s, ETA~%.0fmin)",
                        page, total_inserted,
                        datetime.utcfromtimestamp(oldest_ts).strftime("%Y-%m-%d %H:%M"),
                        pps, eta_min,
                    )
                if oldest_ts <= target_ts or page >= 50_000:
                    break
                if rate_limit_s > 0:
                    time.sleep(rate_limit_s)
            conn.commit()
        finally:
            try:
                conn.close()
            except Exception:
                pass
        self._sync_meta_table()
        elapsed = time.time() - t0
        log.info("ensure_history done | pages=%s new_rows=%s elapsed=%.1fs (%.1f page/s)",
                 page, total_inserted, elapsed, page / max(elapsed, 1e-6))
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
            rows = self._request_okx(self.HISTORY_CANDLES_PATH, {"instId": self.symbol, "bar": bar, "limit": "100", "after": str(curr_after)}, timeout=10)
            if not rows:
                break
            df_page = self._rows_to_dataframe(rows)
            if df_page.empty:
                break
            total_inserted += self._store_dataframe_to_db(df_page)
            curr_after = int(pd.to_datetime(df_page["timestamp"].min()).timestamp()) * 1000
            time.sleep(0.03)
        self._sync_meta_table()
        return total_inserted

    def ensure_and_sync_funding(self, max_pages: int = 30) -> Dict[str, Any]:
        self._ensure_db_schema()
        if not self.db_available:
            return {"status": "error", "msg": "DB unavailable", "inserted": 0}
        path = "/api/v5/public/funding-rate-history"
        total = 0
        cursor_ms = None
        pages = 0
        try:
            for pages in range(1, max_pages + 1):
                params: Dict[str, Any] = {"instId": self.symbol, "limit": "100"}
                if cursor_ms is not None:
                    params["after"] = str(cursor_ms)
                rows = self._request_okx(path, params, timeout=10)
                if not rows:
                    break
                records = []
                oldest_ms = None
                for r in rows:
                    try:
                        ts_ms = int(r[3] if len(r) > 3 else r[2])
                        rate = float(r[1])
                    except Exception:
                        continue
                    records.append((self.symbol, ts_ms // 1000, rate))
                    if oldest_ms is None or ts_ms < oldest_ms:
                        oldest_ms = ts_ms
                if not records:
                    break
                try:
                    with self._connect() as conn:
                        before = conn.total_changes
                        conn.executemany("INSERT OR IGNORE INTO funding (symbol, ts, rate) VALUES (?, ?, ?)", records)
                        conn.commit()
                        total += max(conn.total_changes - before, 0)
                except Exception as e:
                    log.warning("funding store: %s", e)
                    break
                if oldest_ms is None:
                    break
                cursor_ms = oldest_ms
                if len(rows) < 100:
                    break
                time.sleep(0.05)
        except Exception as e:
            log.exception("ensure_and_sync_funding: %s", e)
            return {"status": "error", "msg": str(e), "inserted": total}
        msg = f"funding sync pages={pages} inserted={total}"
        log.info(msg)
        return {"status": "ok", "msg": msg, "inserted": total, "pages": pages}

    def _get_db_min_timestamp(self) -> Optional[int]:
        if not self.db_available or not self.db_path.exists():
            return None
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT MIN(ts) FROM ohlcv WHERE symbol=? AND bar=?", (self.symbol, self.timeframe)).fetchone()
                if row and row[0] is not None:
                    return int(row[0])
        except Exception as e:
            log.warning("_get_db_min_timestamp: %s", e)
        return None

    def _get_db_max_timestamp(self) -> Optional[int]:
        if not self.db_available or not self.db_path.exists():
            return None
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT MAX(ts) FROM ohlcv WHERE symbol=? AND bar=?", (self.symbol, self.timeframe)).fetchone()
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

    def _store_okx_rows_conn(self, conn: sqlite3.Connection, rows: List[Any]) -> Tuple[int, Optional[int]]:
        records = []
        oldest_ts = None
        for r in rows:
            try:
                ts_ms = int(r[0])
                ts_s = ts_ms // 1000
                records.append((
                    self.symbol, self.timeframe, ts_s,
                    float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]),
                    0.0, 0.0, 0.0,
                ))
                if oldest_ts is None or ts_s < oldest_ts:
                    oldest_ts = ts_s
            except Exception:
                continue
        if not records:
            return 0, oldest_ts
        before = conn.total_changes
        conn.executemany(
            """INSERT OR IGNORE INTO ohlcv
            (symbol, bar, ts, open, high, low, close, vol, buy_vol, sell_vol, cvd)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            records,
        )
        conn.commit()
        return max(conn.total_changes - before, 0), oldest_ts

    def _store_dataframe_to_db(self, df: pd.DataFrame) -> int:
        if df.empty or not self.db_available:
            return 0
        if "ts_s" in df.columns:
            ts = df["ts_s"].astype("int64").to_numpy()
        else:
            ts = (pd.to_datetime(df["timestamp"]).astype("int64") // 10**9).to_numpy()
        n = len(df)
        records_db = list(zip(
            [self.symbol] * n, [self.timeframe] * n, ts.tolist(),
            df["open"].astype(float).tolist(), df["high"].astype(float).tolist(),
            df["low"].astype(float).tolist(), df["close"].astype(float).tolist(),
            df["volume"].astype(float).tolist(),
            [0.0] * n, [0.0] * n, [0.0] * n,
        ))
        try:
            with self._connect() as conn:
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
            log.exception("store ohlcv failed: %s", e)
            self._switch_to_fresh_db("store_fail")
            try:
                self._create_schema()
            except Exception:
                self.db_available = False
            return 0
        except Exception as e:
            log.exception("store ohlcv failed: %s", e)
            return 0

    def _sync_meta_table(self) -> None:
        if not self.db_available or not self.db_path.exists():
            return
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COUNT(*), MIN(ts), MAX(ts) FROM ohlcv WHERE symbol=? AND bar=?",
                    (self.symbol, self.timeframe),
                ).fetchone()
                if row and row[0] and row[0] > 0:
                    cnt, ts_min, ts_max = int(row[0]), int(row[1]), int(row[2])
                    conn.execute(
                        """INSERT OR REPLACE INTO meta (symbol, bar, n_bars, ts_min, ts_max, built_at)
                        VALUES (?, ?, ?, ?, ?, ?)""",
                        (self.symbol, self.timeframe, cnt, ts_min, ts_max,
                         datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    )
                    conn.commit()
        except Exception as e:
            log.warning("meta sync failed: %s", e)

    def update_and_merge_to_local(self, latest_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        try:
            self._ensure_db_schema()
        except Exception:
            self.db_available = False
        latest_df = self.fetch_latest_okx_candles(limit=120)
        if latest_df is not None and not latest_df.empty and self.db_available:
            try:
                self._store_dataframe_to_db(latest_df)
                self._sync_meta_table()
            except Exception as e:
                log.warning("store latest failed: %s", e)
        if self.db_available:
            try:
                with self._connect() as conn:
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
                self.db_available = False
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
