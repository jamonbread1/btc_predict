"""本地 OKX 历史库读取（兼容 arena: okx_history/bars.db）。

表结构：
  ohlcv(symbol, bar, ts, open, high, low, close, vol, ...)
  ts = Unix 秒（UTC）
默认 symbol=BTC-USDT-SWAP, bar=5m
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

logger = logging.getLogger("data.history_store")

CANDIDATE_DB_PATHS = [
    Path("okx_history/bars.db"),
    Path("okx_history/bars_recovered.db"),
    Path("data/okx_history/bars.db"),
    Path("../okx_history/bars.db"),
    Path(__file__).resolve().parents[1] / "okx_history" / "bars.db",
    Path(__file__).resolve().parents[2] / "okx_history" / "bars.db",
]


def find_db_path(explicit: Optional[str] = None) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    for p in CANDIDATE_DB_PATHS:
        try:
            if p.exists() and p.stat().st_size > 0:
                return p.resolve()
        except Exception:
            continue
    return None


def _connect(path: Path, timeout: float = 15.0) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=timeout, check_same_thread=False)
    conn.execute("PRAGMA busy_timeout=8000")
    return conn


def list_symbols_bars(db_path: Optional[Path] = None) -> List[Tuple[str, str, int]]:
    path = db_path or find_db_path()
    if path is None:
        return []
    try:
        with _connect(path) as conn:
            rows = conn.execute(
                "SELECT symbol, bar, COUNT(*) FROM ohlcv GROUP BY symbol, bar ORDER BY COUNT(*) DESC"
            ).fetchall()
            return [(str(a), str(b), int(c)) for a, b, c in rows]
    except Exception as e:
        logger.warning("list symbols failed: %s", e)
        return []


def load_ohlcv(
    symbol: str = "BTC-USDT-SWAP",
    bar: str = "5m",
    limit: Optional[int] = None,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    """返回列: ts(UTC tz-aware), open, high, low, close, vol, volume

    limit: 最近 N 根；None=全表。
    """
    path = find_db_path(db_path)
    if path is None:
        logger.debug("no okx_history db found")
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "vol", "volume"])

    bar_aliases = [bar]
    if bar == "5m":
        bar_aliases += ["5M", "5min"]
    if bar == "1m":
        bar_aliases += ["1M", "1min"]
    if bar.lower() in ("1d", "1day", "day"):
        bar_aliases = list(dict.fromkeys([bar, "1d", "1D", "1day", "1Day", "day", "daily"]))

    symbols = [symbol]
    if symbol == "BTC-USDT-SWAP":
        symbols += ["BTC-USDT", "BTC-USDT-SWAP"]
    elif symbol == "BTC-USDT":
        symbols += ["BTC-USDT-SWAP"]

    try:
        with _connect(path) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "ohlcv" not in tables:
                logger.warning("db %s has no ohlcv table", path)
                return pd.DataFrame()

            df = None
            for sym in symbols:
                for b in bar_aliases:
                    if limit:
                        q = (
                            "SELECT ts, open, high, low, close, vol FROM ("
                            "SELECT ts, open, high, low, close, vol FROM ohlcv "
                            "WHERE symbol=? AND bar=? ORDER BY ts DESC LIMIT ?"
                            ") ORDER BY ts ASC"
                        )
                        params = (sym, b, int(limit))
                    else:
                        q = (
                            "SELECT ts, open, high, low, close, vol FROM ohlcv "
                            "WHERE symbol=? AND bar=? ORDER BY ts ASC"
                        )
                        params = (sym, b)
                    tmp = pd.read_sql_query(q, conn, params=params)
                    if tmp is not None and not tmp.empty:
                        df = tmp
                        logger.info(
                            "loaded ohlcv db=%s symbol=%s bar=%s n=%d range=%s→%s",
                            path.name, sym, b, len(df),
                            int(df["ts"].iloc[0]), int(df["ts"].iloc[-1]),
                        )
                        break
                if df is not None and not df.empty:
                    break

            if df is None or df.empty:
                rows = list_symbols_bars(path)
                if not rows:
                    return pd.DataFrame()
                sym, b, _ = rows[0]
                if limit:
                    q = (
                        "SELECT ts, open, high, low, close, vol FROM ("
                        "SELECT ts, open, high, low, close, vol FROM ohlcv "
                        "WHERE symbol=? AND bar=? ORDER BY ts DESC LIMIT ?"
                        ") ORDER BY ts ASC"
                    )
                    df = pd.read_sql_query(q, conn, params=(sym, b, int(limit)))
                else:
                    df = pd.read_sql_query(
                        "SELECT ts, open, high, low, close, vol FROM ohlcv WHERE symbol=? AND bar=? ORDER BY ts ASC",
                        conn, params=(sym, b),
                    )
                logger.warning("fallback load symbol=%s bar=%s n=%d", sym, b, len(df))

    except Exception as e:
        logger.exception("load_ohlcv failed: %s", e)
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "vol", "volume"])

    ts_max = float(df["ts"].max())
    unit = "ms" if ts_max > 1e12 else "s"
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"].astype("int64"), unit=unit, utc=True)
    for c in ("open", "high", "low", "close", "vol"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = df["vol"]
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    return df


def db_status() -> dict:
    path = find_db_path()
    if path is None:
        return {"found": False, "path": None, "series": []}
    series = [{"symbol": s, "bar": b, "n": n} for s, b, n in list_symbols_bars(path)]
    return {"found": True, "path": str(path), "series": series}
