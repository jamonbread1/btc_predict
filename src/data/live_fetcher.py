"""OKX 行情同步：最新/历史 K 线拉取入库、近端缺口补齐、1m→5m 近端合成。
SQLite 统一走 src.utils.db（WAL + busy_timeout）；损坏库自动切换备用路径。"""
from __future__ import annotations

import shutil
import time
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from src.utils.db import connect as db_connect
from src.utils.db import schema_write_lock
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
        self._schema_checked = False   # integrity_check 全库扫描很慢，每进程只做一次
        self.okx_bar_map = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1H": "1H", "4H": "4H", "1D": "1D"}
        self._disabled_eps: set = set()  # OKX 返回 404 的端点：已下线，本进程不再请求
        self._http = requests.Session()
        self._http.headers.update({"User-Agent": "btc-predict/1.1 (+research)"})
        try:
            self._ensure_db_schema()
        except Exception as e:
            log.error("DB init soft-fail (API-only mode): %s", e)
            self.db_available = False

    def _connect(self, timeout: float = 30.0):
        # 统一走 db gateway：busy_timeout 避免多线程写冲突报错
        return db_connect(self.db_path, timeout=timeout)

    def _db_is_healthy(self) -> bool:
        if not self.db_path.exists():
            return True
        try:
            with self._connect(timeout=3.0) as conn:
                row = conn.execute("PRAGMA integrity_check").fetchone()
                if not row or str(row[0]).lower() != "ok":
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
                return
            except Exception as e:
                log.error("cannot move malformed DB: %s", e)
            try:
                self.db_path.unlink(missing_ok=True)
                return
            except Exception as e:
                log.error("cannot unlink malformed DB: %s", e)
        self.db_path = parent / f"bars_recovered_{ts}.db"

    def _create_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with db_connect(self.db_path, wal=True) as conn:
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
            # 衍生品快照（因子引擎数据源）：OI/资金费率/多空比/主动买卖量
            c.execute("""CREATE TABLE IF NOT EXISTS derivatives (
                symbol TEXT NOT NULL, ts INTEGER NOT NULL,
                oi REAL, funding REAL, ls_ratio REAL, taker_buy REAL, taker_sell REAL,
                PRIMARY KEY (symbol, ts));""")
            conn.commit()
        self.db_available = True

    def _ensure_db_schema(self) -> None:
        """每进程只做一次完整性检查 + 建表（结构操作持写锁，避开后台任务竞争）。
        之后快速路径只校验标记位，不再全库 integrity_check。"""
        if self._schema_checked and self.db_available:
            return
        try:
            with schema_write_lock():
                if self.db_path.exists() and not self._db_is_healthy():
                    self._switch_to_fresh_db("integrity_fail")
                self._create_schema()
            self._schema_checked = True
        except sqlite3.DatabaseError as e:
            log.error("schema create failed: %s", e)
            with schema_write_lock():
                self._switch_to_fresh_db(str(e))
                try:
                    self._create_schema()
                except Exception as e2:
                    log.error("schema still failed: %s", e2)
                    self.db_available = False
            self._schema_checked = True
        except Exception as e:
            log.error("schema init error: %s", e)
            self.db_available = False

    def _request_okx(self, path: str, params: Dict[str, Any], timeout: int = 8, retries: int = 3) -> Optional[List[Any]]:
        if path in self._disabled_eps:
            return None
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
                        if str(body.get("code")) == "404":
                            self._disabled_eps.add(path)
                            okx_log.warning("endpoint gone (code 404), disabled for this process: %s", path)
                            return None
                        okx_log.warning("OKX code=%s msg=%s", body.get("code"), body.get("msg"))
                    elif resp.status_code == 404:
                        # 端点已被 OKX 下线（路径错误或废弃），重试无意义，本进程停用
                        self._disabled_eps.add(path)
                        okx_log.warning("endpoint gone (404), disabled for this process: %s", path)
                        return None
                    elif resp.status_code == 429:
                        time.sleep(0.4 * attempt)
                    else:
                        okx_log.warning("HTTP %s %s", resp.status_code, resp.text[:200])
                except Exception as e:
                    last_err = e
            time.sleep(0.15 * attempt)
        if last_err:
            log.error("OKX request exhausted path=%s err=%s", path, last_err)
        return None

    def fetch_latest_okx_candles(self, limit: int = 120) -> Optional[pd.DataFrame]:
        bar = self.okx_bar_map.get(self.timeframe, "5m")
        rows = self._request_okx(self.CANDLES_PATH, {"instId": self.symbol, "bar": bar, "limit": str(min(limit, 300))})
        if rows:
            df = self._rows_to_dataframe(rows)
            log.info("fetched latest candles n=%s", len(df))
            return df
        return None

    def ensure_history(
        self,
        start_dt: Optional[datetime] = None,
        rate_limit_s: float = 0.03,
        progress_every: int = 20,
        progress_callback=None,
        cancel_event=None,
    ) -> int:
        self._ensure_db_schema()
        if not self.db_available:
            return 0
        target = start_dt or DEFAULT_HISTORY_START
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        target_ts = int(target.timestamp())
        min_ts = self._get_db_min_timestamp()
        if min_ts is not None and min_ts <= target_ts:
            if progress_callback:
                progress_callback({
                    "page": 0, "total_inserted": 0,
                    "oldest_iso": datetime.utcfromtimestamp(min_ts).strftime("%Y-%m-%d"),
                    "pages_per_sec": 0, "eta_min": 0, "message": "已覆盖目标时间",
                })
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
                if cancel_event is not None and cancel_event.is_set():
                    log.info("ensure_history cancelled page=%s total=%s", page, total_inserted)
                    break
                page += 1
                rows = self._request_okx(
                    self.HISTORY_CANDLES_PATH,
                    {"instId": self.symbol, "bar": bar, "limit": "100", "after": str(cursor_ms)},
                    timeout=12, retries=2,
                )
                if not rows:
                    break
                inserted, oldest_ts = self._store_okx_rows_conn(conn, rows)
                total_inserted += inserted
                if oldest_ts is None:
                    break
                cursor_ms = oldest_ts * 1000
                elapsed = max(time.time() - t0, 1e-6)
                pps = page / elapsed
                remaining_est = max(oldest_ts - target_ts, 0) / 300.0 / 100.0
                eta_min = (remaining_est / max(pps, 0.01)) / 60.0
                oldest_iso = datetime.utcfromtimestamp(oldest_ts).strftime("%Y-%m-%d %H:%M")
                if page % progress_every == 0 or page == 1:
                    log.info("backfill page=%s total=%s oldest=%s (%.1f page/s)", page, total_inserted, oldest_iso, pps)
                if progress_callback is not None:
                    try:
                        progress_callback({
                            "page": page, "total_inserted": total_inserted, "oldest_iso": oldest_iso,
                            "pages_per_sec": pps, "eta_min": eta_min, "message": f"page {page} · {oldest_iso}",
                        })
                    except Exception:
                        pass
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
        return total_inserted

    def compose_5m_from_1m(
        self,
        pages: int = 2,
        replace_recent_bars: int = 36,
    ) -> Dict[str, Any]:
        """用 OKX 1m K 线聚合出 5m 并写库。

        - 与交易所原生 5m 同源，已收盘历史两者一致，不会变更准；
          价值在近端：当前未收盘 5m bar 的内部结构 + 近端缺口更高分辨率补齐。
        - 最近 replace_recent_bars 根用 INSERT OR REPLACE（允许未收盘 bar 刷新），
          更早的用 INSERT OR IGNORE（不覆盖已定稿历史）。
        """
        if not self.db_available:
            return {"status": "error", "msg": "db unavailable"}
        frames = []
        cursor_ms = int(time.time() * 1000)
        for _ in range(max(1, int(pages))):
            rows = self._request_okx(
                self.HISTORY_CANDLES_PATH,
                {"instId": self.symbol, "bar": "1m", "limit": "100", "after": str(cursor_ms)},
                timeout=10, retries=2,
            )
            if not rows:
                break
            df1 = self._rows_to_dataframe(rows)
            if df1.empty:
                break
            frames.append(df1)
            cursor_ms = int(df1["timestamp"].min().timestamp()) * 1000
            time.sleep(0.03)
        if not frames:
            return {"status": "empty", "inserted": 0, "bars_5m": 0}

        df1 = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["timestamp"])
        ts_s = (to_naive_utc(df1["timestamp"]).astype("int64") // 10**9).astype("int64")
        df1["ts5"] = (ts_s // 300) * 300
        grp = df1.groupby("ts5", sort=True)
        agg = grp.agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"),
            close=("close", "last"), vol=("volume", "sum"),
        ).reset_index()

        now_floor = (int(time.time()) // 300) * 300
        replace_from = now_floor - int(replace_recent_bars) * 300
        recent = agg[agg["ts5"] >= replace_from]
        older = agg[agg["ts5"] < replace_from]

        def records_of(part):
            return [
                (self.symbol, self.timeframe, int(r.ts5), float(r.open), float(r.high),
                 float(r.low), float(r.close), float(r.vol), 0.0, 0.0, 0.0)
                for r in part.itertuples()
            ]

        inserted, replaced = 0, 0
        try:
            with self._connect() as conn:
                if not older.empty:
                    before = conn.total_changes
                    conn.executemany(
                        "INSERT OR IGNORE INTO ohlcv (symbol, bar, ts, open, high, low, close, vol, buy_vol, sell_vol, cvd) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        records_of(older),
                    )
                    inserted += max(conn.total_changes - before, 0)
                if not recent.empty:
                    before = conn.total_changes
                    conn.executemany(
                        "INSERT OR REPLACE INTO ohlcv (symbol, bar, ts, open, high, low, close, vol, buy_vol, sell_vol, cvd) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        records_of(recent),
                    )
                    replaced += max(conn.total_changes - before, 0)
                conn.commit()
            self._sync_meta_table()
            log.info("compose 1m→5m: 1m=%s → 5m=%s inserted=%s refreshed=%s", len(df1), len(agg), inserted, replaced)
            return {
                "status": "ok", "bars_1m": int(len(df1)), "bars_5m": int(len(agg)),
                "inserted": int(inserted), "refreshed_recent": int(replaced),
            }
        except Exception as e:
            log.warning("compose 1m→5m store failed: %s", e)
            return {"status": "error", "msg": str(e)}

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
        total = 0
        cursor_ms = None
        pages = 0
        try:
            for pages in range(1, max_pages + 1):
                params: Dict[str, Any] = {"instId": self.symbol, "limit": "100"}
                if cursor_ms is not None:
                    params["after"] = str(cursor_ms)
                rows = self._request_okx("/api/v5/public/funding-rate-history", params, timeout=10)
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
                with self._connect() as conn:
                    before = conn.total_changes
                    conn.executemany("INSERT OR IGNORE INTO funding (symbol, ts, rate) VALUES (?, ?, ?)", records)
                    conn.commit()
                    total += max(conn.total_changes - before, 0)
                if oldest_ms is None or len(rows) < 100:
                    break
                cursor_ms = oldest_ms
                time.sleep(0.05)
        except Exception as e:
            return {"status": "error", "msg": str(e), "inserted": total}
        return {"status": "ok", "msg": f"funding pages={pages} inserted={total}", "inserted": total, "pages": pages}

    def sync_derivatives(self) -> Dict[str, Any]:
        """同步衍生品指标 → derivatives 表（5m bar 对齐，UPSERT 按列保留已有值）。

        - 每周期快照：OI、当期资金费率
        - 近端历史：多空持仓比 / 主动买卖量（rubik 接口，最近 100 个 5m 点）
        - 表为空时先用 rubik 历史回填近端（接口只提供近期窗口）
        离线或接口失败软返回，绝不影响行情主流程。
        """
        if not self.db_available:
            return {"status": "error", "msg": "db unavailable"}
        self._ensure_db_schema()
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT COUNT(*) FROM derivatives WHERE symbol=?", (self.symbol,)).fetchone()
                existing = int(row[0]) if row else 0
        except Exception:
            existing = 0

        rows: Dict[int, Dict[str, float]] = {}

        def put(ts_s: int, **kw):
            rec = rows.setdefault(ts_s, {})
            for k, v in kw.items():
                if v is not None:
                    rec[k] = float(v)

        # 当期 OI（张数）
        try:
            d = self._request_okx("/api/v5/public/open-interest",
                                  {"instType": "SWAP", "instId": self.symbol}, timeout=8, retries=1)
            if d:
                oi_val = float(d[0].get("oi") or 0.0)
                snap_ts = (int(time.time()) // 300) * 300
                put(snap_ts, oi=oi_val)
        except Exception:
            pass

        # 当期资金费率
        try:
            d = self._request_okx("/api/v5/public/funding-rate",
                                  {"instId": self.symbol}, timeout=8, retries=1)
            if d:
                fr = float(d[0].get("fundingRate") or 0.0)
                ts_ms = int(d[0].get("fundingTime") or int(time.time() * 1000))
                put((ts_ms // 1000 // 300) * 300, funding=fr)
        except Exception:
            pass

        # 多空持仓人数比（最近 100 个 5m 点）
        try:
            d = self._request_okx("/api/v5/rubik/stat/contracts/long-short-account-ratio",
                                  {"ccy": "BTC", "period": "5m"}, timeout=8, retries=1)
            for r in (d or []):
                try:
                    put(int(r[0]) // 1000, ls_ratio=float(r[1]))
                except Exception:
                    continue
        except Exception:
            pass

        # 主动买卖量（taker：最近 100 个 5m 点）
        # 注意：/api/v5/rubik/stat/contracts/taker-volume 已被 OKX 下线（404），
        # 现行端点是 /api/v5/rubik/stat/taker-volume，返回 [ts, sellVol, buyVol]
        try:
            d = self._request_okx("/api/v5/rubik/stat/taker-volume",
                                  {"ccy": "BTC", "instType": "CONTRACTS", "period": "5m"},
                                  timeout=8, retries=1)
            for r in (d or []):
                try:
                    put(int(r[0]) // 1000, taker_buy=float(r[2]), taker_sell=float(r[1]))
                except Exception:
                    continue
        except Exception:
            pass

        # 首次使用：回填 OI 近端历史
        if existing < 2000:
            try:
                d = self._request_okx("/api/v5/rubik/stat/contracts/open-interest-volume",
                                      {"ccy": "BTC", "period": "5m"}, timeout=8, retries=1)
                for r in (d or []):
                    try:
                        put(int(r[0]) // 1000, oi=float(r[1]))
                    except Exception:
                        continue
            except Exception:
                pass

        if not rows:
            return {"status": "offline", "inserted": 0, "rows": 0}

        upsert = """
        INSERT INTO derivatives (symbol, ts, oi, funding, ls_ratio, taker_buy, taker_sell)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, ts) DO UPDATE SET
          oi = COALESCE(excluded.oi, derivatives.oi),
          funding = COALESCE(excluded.funding, derivatives.funding),
          ls_ratio = COALESCE(excluded.ls_ratio, derivatives.ls_ratio),
          taker_buy = COALESCE(excluded.taker_buy, derivatives.taker_buy),
          taker_sell = COALESCE(excluded.taker_sell, derivatives.taker_sell)
        """
        records = [
            (self.symbol, ts, r.get("oi"), r.get("funding"), r.get("ls_ratio"),
             r.get("taker_buy"), r.get("taker_sell"))
            for ts, r in sorted(rows.items())
        ]
        try:
            with self._connect() as conn:
                conn.executemany(upsert, records)
                conn.commit()
            log.info("derivatives sync: %s rows upserted", len(records))
            return {"status": "ok", "rows": len(records)}
        except Exception as e:
            log.warning("derivatives store failed: %s", e)
            return {"status": "error", "msg": str(e)}

    def _get_db_min_timestamp(self) -> Optional[int]:
        if not self.db_available or not self.db_path.exists():
            return None
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT MIN(ts) FROM ohlcv WHERE symbol=? AND bar=?", (self.symbol, self.timeframe)).fetchone()
                if row and row[0] is not None:
                    return int(row[0])
        except Exception:
            pass
        return None

    def _get_db_max_timestamp(self) -> Optional[int]:
        if not self.db_available or not self.db_path.exists():
            return None
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT MAX(ts) FROM ohlcv WHERE symbol=? AND bar=?", (self.symbol, self.timeframe)).fetchone()
                if row and row[0] is not None:
                    return int(row[0])
        except Exception:
            pass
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
                records.append((self.symbol, self.timeframe, ts_s, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), 0.0, 0.0, 0.0))
                if oldest_ts is None or ts_s < oldest_ts:
                    oldest_ts = ts_s
            except Exception:
                continue
        if not records:
            return 0, oldest_ts
        before = conn.total_changes
        conn.executemany(
            """INSERT OR IGNORE INTO ohlcv (symbol, bar, ts, open, high, low, close, vol, buy_vol, sell_vol, cvd)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", records)
        conn.commit()
        return max(conn.total_changes - before, 0), oldest_ts

    def _store_dataframe_to_db(self, df: pd.DataFrame) -> int:
        if df.empty or not self.db_available:
            return 0
        if "ts_s" in df.columns:
            ts = df["ts_s"].astype("int64").to_numpy()
        else:
            # 先统一成 ns 精度再取整秒——datetime64[us/s] 直接 astype(int64) 会得到错的单位
            ts_norm = to_naive_utc(df["timestamp"])
            ts = (ts_norm.astype("int64") // 10**9).astype("int64").to_numpy()
        n = len(df)
        records_db = list(zip(
            [self.symbol] * n, [self.timeframe] * n, ts.tolist(),
            df["open"].astype(float).tolist(), df["high"].astype(float).tolist(),
            df["low"].astype(float).tolist(), df["close"].astype(float).tolist(),
            df["volume"].astype(float).tolist(), [0.0] * n, [0.0] * n, [0.0] * n,
        ))
        try:
            with self._connect() as conn:
                before = conn.total_changes
                conn.executemany(
                    """INSERT OR IGNORE INTO ohlcv (symbol, bar, ts, open, high, low, close, vol, buy_vol, sell_vol, cvd)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", records_db)
                conn.commit()
                return max(conn.total_changes - before, 0)
        except Exception as e:
            log.exception("store ohlcv failed: %s", e)
            return 0

    def _sync_meta_table(self) -> None:
        if not self.db_available or not self.db_path.exists():
            return
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT COUNT(*), MIN(ts), MAX(ts) FROM ohlcv WHERE symbol=? AND bar=?", (self.symbol, self.timeframe)).fetchone()
                if row and row[0] and row[0] > 0:
                    cnt, ts_min, ts_max = int(row[0]), int(row[1]), int(row[2])
                    conn.execute(
                        """INSERT OR REPLACE INTO meta (symbol, bar, n_bars, ts_min, ts_max, built_at) VALUES (?, ?, ?, ?, ?, ?)""",
                        (self.symbol, self.timeframe, cnt, ts_min, ts_max, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    )
                    conn.commit()
        except Exception as e:
            log.warning("meta sync failed: %s", e)

    def _fill_recent_history_pages(self, max_pages: int = 8) -> int:
        """从当前往回拉几页 history-candles，补齐近端缺根。"""
        if not self.db_available:
            return 0
        bar = self.okx_bar_map.get(self.timeframe, "5m")
        cursor_ms = int(time.time() * 1000)
        total = 0
        for _ in range(max_pages):
            rows = self._request_okx(
                self.HISTORY_CANDLES_PATH,
                {"instId": self.symbol, "bar": bar, "limit": "100", "after": str(cursor_ms)},
                timeout=10, retries=2,
            )
            if not rows:
                break
            df = self._rows_to_dataframe(rows)
            if df is None or df.empty:
                break
            total += self._store_dataframe_to_db(df)
            oldest_ts = int(pd.to_datetime(df["timestamp"]).min().timestamp())
            cursor_ms = oldest_ts * 1000
            time.sleep(0.04)
        if total:
            self._sync_meta_table()
            log.info("recent history fill inserted=%s", total)
        return total

    def update_and_merge_to_local(
        self,
        latest_df: Optional[pd.DataFrame] = None,
        tail_limit: Optional[int] = 6000,
    ) -> pd.DataFrame:
        """拉最新行情 + 补近端缺口 + 返回最近 tail_limit 根（None=全量）。
        预测/展示只需要近期窗口；训练走 DataLoader 全量读，二者分离，避免
        每次同步都把几十万行读进内存。"""
        try:
            self._ensure_db_schema()
        except Exception:
            self.db_available = False
        latest_df = self.fetch_latest_okx_candles(limit=300)
        if latest_df is not None and not latest_df.empty and self.db_available:
            try:
                self._store_dataframe_to_db(latest_df)
                self._sync_meta_table()
            except Exception as e:
                log.warning("store latest failed: %s", e)
        # 补近端缺口：用 history-candles 往回翻几页
        if self.db_available:
            try:
                self._fill_recent_history_pages(max_pages=8)
            except Exception as e:
                log.warning("recent fill skipped: %s", e)
        if self.db_available:
            try:
                query = "SELECT ts, open, high, low, close, vol AS volume, buy_vol, sell_vol, cvd FROM ohlcv WHERE symbol=? AND bar=? ORDER BY ts ASC"
                if tail_limit:
                    query = (
                        "SELECT ts, open, high, low, close, vol AS volume, buy_vol, sell_vol, cvd FROM ("
                        "SELECT * FROM ohlcv WHERE symbol=? AND bar=? ORDER BY ts DESC LIMIT ?"
                        ") ORDER BY ts ASC"
                    )
                    params = (self.symbol, self.timeframe, int(tail_limit))
                else:
                    params = (self.symbol, self.timeframe)
                with self._connect() as conn:
                    df_db = pd.read_sql_query(query, conn, params=params)
                if not df_db.empty:
                    df_db["timestamp"] = to_naive_utc(pd.to_datetime(df_db["ts"], unit="s", utc=True))
                    return df_db.drop(columns=["ts"], errors="ignore")
            except Exception as e:
                log.warning("read ohlcv tail failed: %s", e)
        if latest_df is not None and not latest_df.empty:
            return latest_df.copy()
        if self.save_path.exists():
            try:
                return pd.read_csv(self.save_path)
            except Exception:
                pass
        return self._simulate_live_tick_extension()

    def _simulate_live_tick_extension(self) -> pd.DataFrame:
        now_ts = pd.Timestamp.now(tz="UTC").floor("5min").tz_localize(None)
        df_new = pd.DataFrame([{"timestamp": now_ts, "open": 65000.0, "high": 65100.0, "low": 64900.0, "close": 65050.0, "volume": 100.0}])
        df_new["timestamp"] = to_naive_utc(df_new["timestamp"])
        return df_new
