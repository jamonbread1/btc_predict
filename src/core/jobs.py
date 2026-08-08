"""后台任务管理器。

替代 Streamlit 时代的「裸线程 + 页面轮询」：
- 全部长任务（训练/回测/回填/资金费率同步）在此登记，前端只轮询 REST 状态
- 计算密集型任务（train/evaluate/backtest）共用一把 COMPUTE_LOCK，
  同一时间只有一个跑，防止并发训练打爆内存（历史"多线程冲突"的根因之一）
- IO 型任务（backfill、funding）可独立并行
- 每个任务提供 cancel_event；进度 throttled 地写入共享 dict（线程安全）
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

COMPUTE_LOCK = threading.Lock()          # 训练/回测/在线迭代互斥
KINDS_COMPUTE = {"train", "backtest", "evaluate", "retrain", "factor_mine"}


@dataclass
class Job:
    id: str
    kind: str
    label: str = ""
    state: str = "queued"                  # queued|running|done|error|cancelled
    progress: Dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _fn: Optional[Callable[["Job"], Any]] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "state": self.state,
            "progress": dict(self.progress),
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 1)
            if self.started_at else 0.0,
        }


class JobManager:
    _instance: Optional["JobManager"] = None
    _inst_lock = threading.Lock()

    def __init__(self, max_history: int = 50):
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        self._max_history = max_history

    @classmethod
    def instance(cls) -> "JobManager":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = JobManager()
            return cls._instance

    def submit(
        self,
        kind: str,
        fn: Callable[[Job], Any],
        label: str = "",
        dedupe: bool = True,
    ) -> Job:
        """登记任务。dedupe=True 时同 kind 任务在运行/排队中则不重复创建。"""
        with self._lock:
            if dedupe:
                for j in self._jobs.values():
                    if j.kind == kind and j.state in ("queued", "running"):
                        return j
            job = Job(id=uuid.uuid4().hex[:12], kind=kind, label=label or kind, _fn=fn)
            self._jobs[job.id] = job
            self._prune_history_locked()

        thread = threading.Thread(target=self._run, args=(job,), name=f"job-{kind}-{job.id}", daemon=True)
        thread.start()
        return job

    def _run(self, job: Job) -> None:
        acquired = False
        try:
            if job.kind in KINDS_COMPUTE:
                job.progress = {"phase": "waiting", "msg": "等待计算资源（另一训练/回测任务运行中）…"}
                COMPUTE_LOCK.acquire()
                acquired = True
            with self._lock:
                job.state = "running"
                job.started_at = time.time()
            if job._fn is None:
                raise RuntimeError("job has no callable")
            result = job._fn(job)
            with self._lock:
                if job.state != "cancelled":
                    job.state = "done" if not job.cancel_event.is_set() else "cancelled"
                job.result = result
        except Exception as e:
            traceback.print_exc()
            with self._lock:
                job.state = "error"
                job.error = str(e)
        finally:
            with self._lock:
                job.finished_at = time.time()
            if acquired:
                COMPUTE_LOCK.release()

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 20) -> list:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict() for j in items[:limit]]

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None:
            return False
        job.cancel_event.set()
        with self._lock:
            if job.state == "queued":
                job.state = "cancelled"
                job.finished_at = time.time()
        return True

    def update_progress(self, job_id: str, **kwargs) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.progress.update(kwargs)

    def _prune_history_locked(self) -> None:
        if len(self._jobs) <= self._max_history:
            return
        done = [j for j in self._jobs.values() if j.state in ("done", "error", "cancelled")]
        done.sort(key=lambda j: j.finished_at or j.created_at)
        for j in done[: max(0, len(self._jobs) - self._max_history)]:
            self._jobs.pop(j.id, None)
