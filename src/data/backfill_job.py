"""后台历史回填任务：不阻塞 Streamlit 主线程。"""
from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class BackfillStatus:
    state: str = "idle"  # idle | running | done | error | cancelled
    page: int = 0
    total_inserted: int = 0
    oldest_iso: str = ""
    pages_per_sec: float = 0.0
    eta_min: float = 0.0
    message: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "page": self.page,
            "total_inserted": self.total_inserted,
            "oldest_iso": self.oldest_iso,
            "pages_per_sec": round(self.pages_per_sec, 2),
            "eta_min": round(self.eta_min, 1),
            "message": self.message,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 1)
            if self.started_at
            else 0.0,
        }


class HistoryBackfillJob:
    """进程内单例后台任务。"""

    _jobs: Dict[str, "HistoryBackfillJob"] = {}
    _lock = threading.Lock()

    def __init__(self, key: str = "default"):
        self.key = key
        self._thread: Optional[threading.Thread] = None
        self._cancel = threading.Event()
        self._status_lock = threading.Lock()
        self.status = BackfillStatus()

    @classmethod
    def get(cls, key: str = "default") -> "HistoryBackfillJob":
        with cls._lock:
            if key not in cls._jobs:
                cls._jobs[key] = HistoryBackfillJob(key)
            return cls._jobs[key]

    def is_running(self) -> bool:
        with self._status_lock:
            return self.status.state == "running"

    def get_status(self) -> Dict[str, Any]:
        with self._status_lock:
            return self.status.to_dict()

    def request_cancel(self) -> None:
        self._cancel.set()
        with self._status_lock:
            if self.status.state == "running":
                self.status.message = "正在取消…"

    def _set(self, **kwargs) -> None:
        with self._status_lock:
            for k, v in kwargs.items():
                setattr(self.status, k, v)

    def start(self, fetcher, rate_limit_s: float = 0.03) -> bool:
        with self._status_lock:
            if self.status.state == "running":
                return False
            if self._thread is not None and self._thread.is_alive():
                return False
            self.status = BackfillStatus(
                state="running",
                message="后台回填已启动",
                started_at=time.time(),
            )
        self._cancel.clear()

        def _run():
            try:
                def on_progress(info: Dict[str, Any]):
                    if self._cancel.is_set():
                        return
                    self._set(
                        page=int(info.get("page", 0)),
                        total_inserted=int(info.get("total_inserted", 0)),
                        oldest_iso=str(info.get("oldest_iso", "")),
                        pages_per_sec=float(info.get("pages_per_sec", 0)),
                        eta_min=float(info.get("eta_min", 0)),
                        message=str(info.get("message", "")),
                    )

                n = fetcher.ensure_history(
                    rate_limit_s=rate_limit_s,
                    progress_callback=on_progress,
                    cancel_event=self._cancel,
                )
                if self._cancel.is_set():
                    self._set(
                        state="cancelled",
                        finished_at=time.time(),
                        message=f"已取消 · 本轮新增 {n} 行（可继续回填）",
                    )
                else:
                    self._set(
                        state="done",
                        finished_at=time.time(),
                        total_inserted=n if n else self.status.total_inserted,
                        message=f"完成 · 本轮新增 {n} 行",
                    )
            except Exception as e:
                self._set(
                    state="error",
                    finished_at=time.time(),
                    error=str(e),
                    message=f"失败: {e}",
                )
                traceback.print_exc()

        self._thread = threading.Thread(
            target=_run, name=f"history-backfill-{self.key}", daemon=True
        )
        self._thread.start()
        return True
