"""
统一 TTL 缓存：内存 + 可选落盘。
用于 K 线、预测结果、挖掘中间结果等。
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("btc_predict.util.cache")

DEFAULT_DISK_DIR = Path(__file__).resolve().parents[1] / "runtime_cache"


class TTLCache:
    def __init__(
        self,
        name: str = "default",
        default_ttl: float = 30.0,
        disk_dir: Optional[Path] = None,
        persist: bool = True,
    ) -> None:
        self.name = name
        self.default_ttl = default_ttl
        self.persist = persist
        self.disk_dir = Path(disk_dir) if disk_dir else DEFAULT_DISK_DIR / name
        if self.persist:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._store: Dict[str, Dict[str, Any]] = {}  # key -> {v, exp, ts}

    def _disk_path(self, key: str) -> Path:
        safe = key.replace("/", "_").replace(":", "_")[:180]
        return self.disk_dir / f"{safe}.json"

    def get(self, key: str, default: Any = None) -> Any:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item and item["exp"] > now:
                return item["v"]
            if item:
                del self._store[key]

        if self.persist:
            path = self._disk_path(key)
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    # disk 用 wall clock
                    if data.get("exp_wall", 0) > time.time():
                        val = data["v"]
                        ttl_left = max(1.0, data["exp_wall"] - time.time())
                        self.set(key, val, ttl=ttl_left)
                        return val
                except Exception as e:
                    logger.debug("disk cache read fail %s: %s", key, e)
        return default

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        ttl = self.default_ttl if ttl is None else ttl
        now = time.monotonic()
        with self._lock:
            self._store[key] = {"v": value, "exp": now + ttl, "ts": now}
        if self.persist:
            try:
                payload = {
                    "v": value,
                    "exp_wall": time.time() + ttl,
                    "key": key,
                    "saved_at": time.time(),
                }
                self._disk_path(key).write_text(
                    json.dumps(payload, ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
            except Exception as e:
                logger.debug("disk cache write fail %s: %s", key, e)

    def invalidate(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)
        if self.persist:
            p = self._disk_path(key)
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            n = len(self._store)
        disk_n = 0
        if self.persist and self.disk_dir.exists():
            disk_n = len(list(self.disk_dir.glob("*.json")))
        return {"name": self.name, "memory_keys": n, "disk_files": disk_n}


_global: Optional[TTLCache] = None
_candles_cache: Optional[TTLCache] = None
_predict_disk: Optional[TTLCache] = None


def get_global_cache() -> TTLCache:
    global _global
    if _global is None:
        _global = TTLCache("global", default_ttl=60.0)
    return _global


def get_candles_cache() -> TTLCache:
    global _candles_cache
    if _candles_cache is None:
        _candles_cache = TTLCache("candles", default_ttl=25.0, persist=True)
    return _candles_cache


def get_predict_disk_cache() -> TTLCache:
    global _predict_disk
    if _predict_disk is None:
        _predict_disk = TTLCache("predict", default_ttl=15.0, persist=True)
    return _predict_disk
