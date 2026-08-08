"""SQLite 统一访问入口。

修复历史遗留的多线程冲突：
1. 所有连接显式 busy_timeout，写等待而不是立刻 database is locked
2. 建库时开启 WAL（读不阻塞写、写不阻塞读）
3. 进程级写锁 SERIALIZE_SCHEMA_WRITES，仅包裹建表/搬库等结构操作
"""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

_WRITE_LOCK = threading.RLock()
_DB_SUFFIXES = {".db", ".sqlite", ".sqlite3"}


def connect(db_path, timeout: float = 30.0, wal: bool = False) -> sqlite3.Connection:
    """带 busy_timeout 的连接；wal=True 时确保 WAL 模式（幂等）。"""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=timeout, check_same_thread=False)
    conn.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
    if wal:
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        except sqlite3.DatabaseError:
            pass
    return conn


def schema_write_lock() -> threading.RLock:
    """结构变更（建表/搬库）必须持有此锁，避免与后台任务竞争。"""
    return _WRITE_LOCK
