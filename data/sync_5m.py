"""更新本地 5m K 线到 okx_history/bars.db（arena 兼容）。"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

from data.history_store import find_db_path, CANDIDATE_DB_PATHS

logger = logging.getLogger("data.sync_5m")


def _ensure_db() -> Path:
    path = find_db_path()
    if path is not None:
        return path
    path = Path("okx_history/bars.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS ohlcv (
                symbol TEXT NOT NULL, bar TEXT NOT NULL, ts INTEGER NOT NULL,
                open REAL, high REAL, low REAL, close REAL,
                vol REAL, buy_vol REAL, sell_vol REAL, cvd REAL,
                PRIMARY KEY (symbol, bar, ts))"""
        )
        conn.commit()
    return path.resolve()


def sync_5m_candles(
    symbol: str = "BTC-USDT-SWAP",
    pages: int = 6,
    limit_per: int = 100,
) -> Dict[str, Any]:
    """从 OKX 拉 5m 写入本地库；pages 控制往回翻页数。"""
    from okx import OKXClient
    from okx.endpoints import HISTORY_CANDLES, CANDLES

    path = _ensure_db()
    client = OKXClient()
    all_rows = []
    try:
        chunk = client.get_candles(inst_id=symbol, bar="5m", limit=min(300, limit_per))
        all_rows.extend(chunk or [])
    except Exception as e:
        # 现货回退
        try:
            chunk = client.get_candles(inst_id="BTC-USDT", bar="5m", limit=min(300, limit_per))
            all_rows.extend(chunk or [])
            symbol = "BTC-USDT"
        except Exception as e2:
            return {"ok": False, "error": f"candles failed: {e} / {e2}"}

    cursor_ms = min(int(r[0]) for r in all_rows) if all_rows else int(time.time() * 1000)
    for _ in range(max(0, pages - 1)):
        try:
            data = client._request(
                HISTORY_CANDLES,
                {"instId": symbol, "bar": "5m", "limit": str(limit_per), "after": str(cursor_ms)},
            )
            more = data.get("data") or []
            if not more:
                break
            all_rows.extend(more)
            cursor_ms = min(int(r[0]) for r in more)
            time.sleep(0.05)
        except Exception as e:
            logger.warning("history page: %s", e)
            break

    records = []
    seen = set()
    for r in all_rows:
        try:
            ts_ms = int(r[0])
            ts_s = ts_ms // 1000
            if ts_s in seen:
                continue
            seen.add(ts_s)
            records.append((
                symbol, "5m", ts_s,
                float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]),
                0.0, 0.0, 0.0,
            ))
        except Exception:
            continue

    if not records:
        return {"ok": False, "error": "no rows", "path": str(path)}

    inserted = 0
    with sqlite3.connect(str(path), timeout=30) as conn:
        before = conn.total_changes
        conn.executemany(
            "INSERT OR REPLACE INTO ohlcv (symbol, bar, ts, open, high, low, close, vol, buy_vol, sell_vol, cvd) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            records,
        )
        conn.commit()
        inserted = max(conn.total_changes - before, 0)
        row = conn.execute(
            "SELECT COUNT(*), MIN(ts), MAX(ts) FROM ohlcv WHERE symbol=? AND bar='5m'",
            (symbol,),
        ).fetchone()

    return {
        "ok": True,
        "path": str(path),
        "symbol": symbol,
        "fetched": len(records),
        "upserted": inserted,
        "db_count": int(row[0]) if row else 0,
        "ts_min": int(row[1]) if row and row[1] else None,
        "ts_max": int(row[2]) if row and row[2] else None,
    }
