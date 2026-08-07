"""
OKX 行情同步引擎
- /api/v5/market/candles          最近未完成/已完成 K 线
- /api/v5/market/history-candles  历史深度（每页最多 100，API 强制分页）

说明：
  OKX 历史接口单次最多 100 根，内部必须循环请求。
  对外提供 ensure_history()：调用方无需关心分页，自动回填至目标时间（默认 2019-12-16）。
"""
from __future__ import annotations

import time
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from src.utils.logger import get_logger

log = get_logger("data.live_fetcher")
okx_log = get_logger("okx")

# BTC-USDT-SWAP 正式交易起始（OKX 公告 2019-12-16 06:00 UTC）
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
            "1m": "1m",
            "5m": "5m",
            "15m": "15m",
            "30m": "30m",
            "1H": "1H",
            "4H": "4H",
            "1D": "1D",
        }
        self._ensure_db_schema()

    def _ensure_db_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        q_ohlcv = """
        CREATE TABLE IF NOT EXISTS ohlcv (
            symbol TEXT NOT NULL,
            bar TEXT NOT NULL,
            ts INTEGER NOT NULL,
            open REAL, high REAL, low REAL, close REAL,
            vol REAL, buy_vol REAL, sell_vol REAL, cvd REAL,
            PRIMARY KEY (symbol, bar, ts)
        );
        """
        q_meta = """
        CREATE TABLE IF NOT EXISTS meta (
            symbol TEXT NOT NULL,
            bar TEXT NOT NULL,
            n_bars INTEGER,
            ts_min INTEGER,
            ts_max INTEGER,
            built_at TEXT,
            PRIMARY KEY (symbol, bar)
        );
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(q_ohlcv)
                c.execute(q_meta)
                conn.commit()
        except Exception as e:
            log.exception("schema init failed: %s", e)

    def _request_okx(
        self,
        path: str,
        params: Dict[str, Any],
        timeout: int = 8,
        retries: int = 3,
    ) -> Optional[List[Any]]:
        headers = {"User-Agent": "btc-predict/1.0 (+research)"}
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            for base in self.BASE_URLS:
                url = f"{base}{path}"
                try:
                    t0 = time.time()
                    resp = requests.get(url, params=params, headers=headers, timeout=timeout)
                    elapsed_ms = int((time.time() - t0) * 1000)
                    okx_log.debug(
                        "GET %s params=%s status=%s elapsed=%sms body_len=%s",
                        url, params, resp.status_code, elapsed_ms, len(resp.text),
                    )
                    if resp.status_code == 200:
                        body = resp.json()
                        code = body.get("code")
                        if code == "0" and "data" in body:
                            return body["data"]
                        okx_log.warning("OKX business code=%s msg=%s", code, body.get("msg"))
                    else:
                        okx_log.warning("HTTP %s url=%s text=%s", resp.status_code, url, resp.text[:200])
                except Exception as e:
                    last_err = e
                    okx_log.warning("request error %s attempt=%s: %s", url, attempt, e)
            time.sleep(0.25 * attempt)
        if last_err:
            log.error("OKX request exhausted retries path=%s err=%s", path, last_err)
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

    def ensure_history(
        self,
        start_dt: Optional[datetime] = None,
        rate_limit_s: float = 0.12,
        progress_every: int = 20,
    ) -> int:
        """
        自动连续回填历史，直到库内最早时间 <= start_dt（默认 2019-12-16）。
        调用方无需关心分页；OKX 单次最多 100 根，内部自动循环。

        Returns:
            本次新写入的行数
        """
        target = start_dt or DEFAULT_HISTORY_START
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        target_ts = int(target.timestamp())

        min_ts = self._get_db_min_timestamp()
        max_ts = self._get_db_max_timestamp()

        if min_ts is not None and min_ts <= target_ts:
            log.info(
                "history already covers target | min=%s max=%s target=%s",
                datetime.utcfromtimestamp(min_ts),
                datetime.utcfromtimestamp(max_ts) if max_ts else None,
                target,
            )
            return 0

        # 从「库内最早」或「现在」向更早推进；after = 请求该时间戳之前更旧的数据
        if min_ts and min_ts > 1_000_000_000:
            cursor_ms = min_ts * 1000
            log.info("backfill from existing min %s toward %s", datetime.utcfromtimestamp(min_ts), target)
        else:
            cursor_ms = int(time.time() * 1000)
            log.info("empty DB — backfill from now toward %s", target)

        bar = self.okx_bar_map.get(self.timeframe, "5m")
        total_inserted = 0
        page = 0
        empty_streak = 0

        while True:
            page += 1
            params = {
                "instId": self.symbol,
                "bar": bar,
                "limit": "100",
                "after": str(cursor_ms),
            }
            rows = self._request_okx(self.HISTORY_CANDLES_PATH, params, timeout=10)
            if not rows:
                empty_streak += 1
                log.info("history page %s empty (streak=%s) — stop", page, empty_streak)
                break

            df_page = self._rows_to_dataframe(rows)
            if df_page.empty:
                break

            inserted = self._store_dataframe_to_db(df_page)
            total_inserted += inserted
            empty_streak = 0

            oldest_ts = int(pd.to_datetime(df_page["timestamp"].min()).timestamp())
            newest_ts = int(pd.to_datetime(df_page["timestamp"].max()).timestamp())
            cursor_ms = oldest_ts * 1000

            if page % progress_every == 0 or inserted == 0:
                log.info(
                    "backfill page=%s inserted=%s total=%s window=%s → %s",
                    page,
                    inserted,
                    total_inserted,
                    datetime.utcfromtimestamp(oldest_ts),
                    datetime.utcfromtimestamp(newest_ts),
                )

            if oldest_ts <= target_ts:
                log.info("reached target history start %s (oldest=%s)", target, datetime.utcfromtimestamp(oldest_ts))
                break

            # 保护：单次任务最多约 50 万次请求上限（远超 5m 全历史需要）
            if page >= 50_000:
                log.warning("safety page cap reached (%s)", page)
                break

            time.sleep(rate_limit_s)

        self._sync_meta_table()
        log.info("ensure_history done | pages=%s new_rows=%s", page, total_inserted)
        return total_inserted

    def backfill_earlier_history_okx(self, max_pages: int = 5, after_ms: Optional[int] = None) -> int:
        """
        兼容旧接口：若 max_pages 很大或未限制意图，委托 ensure_history。
        否则按有限页数回填（UI 手动按钮仍可用）。
        """
        if max_pages is None or max_pages >= 10_000:
            return self.ensure_history()

        bar = self.okx_bar_map.get(self.timeframe, "5m")
        if after_ms is None:
            min_ts = self._get_db_min_timestamp()
            if min_ts and min_ts > 1_000_000_000:
                after_ms = int(min_ts) * 1000
                log.info("limited backfill from %s pages=%s", datetime.utcfromtimestamp(min_ts), max_pages)
            else:
                after_ms = int(time.time() * 1000)

        total_inserted = 0
        curr_after = after_ms
        for page in range(1, max_pages + 1):
            params = {
                "instId": self.symbol,
                "bar": bar,
                "limit": "100",
                "after": str(curr_after),
            }
            rows = self._request_okx(self.HISTORY_CANDLES_PATH, params, timeout=10)
            if not rows:
                log.info("limited backfill stop at page %s (empty)", page)
                break
            df_page = self._rows_to_dataframe(rows)
            if df_page.empty:
                break
            inserted = self._store_dataframe_to_db(df_page)
            total_inserted += inserted
            oldest_ts_s = int(pd.to_datetime(df_page["timestamp"].min()).timestamp())
            curr_after = oldest_ts_s * 1000
            log.debug("page %s/%s inserted=%s oldest=%s", page, max_pages, inserted, datetime.utcfromtimestamp(oldest_ts_s))
            time.sleep(0.12)

        self._sync_meta_table()
        log.info("limited backfill done inserted=%s", total_inserted)
        return total_inserted

    def _get_db_min_timestamp(self) -> Optional[int]:
        if not self.db_path.exists():
            return None
        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute("SELECT MIN(ts) FROM ohlcv WHERE symbol=? AND bar=?", (self.symbol, self.timeframe))
                row = c.fetchone()
                if row and row[0] is not None:
                    return int(row[0])
        except Exception as e:
            log.warning("_get_db_min_timestamp: %s", e)
        return None

    def _get_db_max_timestamp(self) -> Optional[int]:
        if not self.db_path.exists():
            return None
        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute("SELECT MAX(ts) FROM ohlcv WHERE symbol=? AND bar=?", (self.symbol, self.timeframe))
                row = c.fetchone()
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
                "timestamp": pd.to_datetime(ts_ms, unit="ms"),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
                "ts_s": ts_ms // 1000,
            })
        df = pd.DataFrame(records)
        if df.empty:
            return df
        df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("datetime64[ns]")
        df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        return df

    def _store_dataframe_to_db(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        records_db = []
        for _, row in df.iterrows():
            records_db.append((
                self.symbol,
                self.timeframe,
                int(row["ts_s"]),
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                float(row["volume"]),
                0.0,
                0.0,
                0.0,
            ))
        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.executemany(
                    """
                    INSERT OR IGNORE INTO ohlcv
                    (symbol, bar, ts, open, high, low, close, vol, buy_vol, sell_vol, cvd)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    records_db,
                )
                conn.commit()
                # sqlite3 rowcount after executemany 不可靠；用 changes()
                return conn.total_changes  # approximate across connection; ok for logging
        except Exception as e:
            log.exception("store ohlcv failed: %s", e)
            return 0

    def _sync_meta_table(self) -> None:
        if not self.db_path.exists():
            return
        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(
                    "SELECT COUNT(*), MIN(ts), MAX(ts) FROM ohlcv WHERE symbol=? AND bar=?",
                    (self.symbol, self.timeframe),
                )
                row = c.fetchone()
                if row and row[0] and row[0] > 0:
                    cnt, ts_min, ts_max = int(row[0]), int(row[1]), int(row[2])
                    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    c.execute(
                        """
                        INSERT OR REPLACE INTO meta (symbol, bar, n_bars, ts_min, ts_max, built_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (self.symbol, self.timeframe, cnt, ts_min, ts_max, now_str),
                    )
                    conn.commit()
                    log.info(
                        "meta synced | n=%s range=%s → %s",
                        f"{cnt:,}",
                        datetime.utcfromtimestamp(ts_min).strftime("%Y-%m-%d"),
                        datetime.utcfromtimestamp(ts_max).strftime("%Y-%m-%d"),
                    )
        except Exception as e:
            log.exception("meta sync failed: %s", e)

    def update_and_merge_to_local(self, latest_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """拉取最新 K 线写入 DB，并返回全量 ohlcv DataFrame。"""
        latest_df = self.fetch_latest_okx_candles(limit=120)
        if latest_df is not None and not latest_df.empty:
            n = self._store_dataframe_to_db(latest_df)
            log.debug("merged latest into db rows_touched≈%s", n)
            self._sync_meta_table()

        try:
            with sqlite3.connect(self.db_path) as conn:
                query = (
                    "SELECT ts, open, high, low, close, vol AS volume, buy_vol, sell_vol, cvd "
                    "FROM ohlcv WHERE symbol=? AND bar=? ORDER BY ts ASC"
                )
                df_db = pd.read_sql_query(query, conn, params=(self.symbol, self.timeframe))
            if not df_db.empty:
                df_db["timestamp"] = pd.to_datetime(df_db["ts"], unit="s").astype("datetime64[ns]")
                df_db = df_db.drop(columns=["ts"], errors="ignore")
                return df_db
        except Exception as e:
            log.warning("read full ohlcv failed: %s", e)

        if self.save_path.exists():
            return pd.read_csv(self.save_path)
        return self._simulate_live_tick_extension()

    def _simulate_live_tick_extension(self) -> pd.DataFrame:
        log.warning("no DB/CSV data — returning synthetic single bar fallback")
        now_ts = pd.Timestamp.utcnow().floor("5min")
        df_new = pd.DataFrame([{
            "timestamp": now_ts,
            "open": 65000.0,
            "high": 65100.0,
            "low": 64900.0,
            "close": 65050.0,
            "volume": 100.0,
        }])
        df_new["timestamp"] = pd.to_datetime(df_new["timestamp"]).astype("datetime64[ns]")
        return df_new
