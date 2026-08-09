"""预测日志表：每根已闭合 5m K 线记录预测 vs 实盘，供偏差校准。

表 pred_log（默认写在与 ohlcv 相同的 bars.db，找不到则 runtime_cache/pred_log.db）：
  - bar_ts: 被预测的那根 K 线开盘 Unix 秒（即决策时刻对应的「下一根」起点）
  - pred_at: 做出预测的时间
  - prob_up / direction: 模型输出
  - actual_up: 实盘是否上涨（close>open 或相对前收，见 actual_mode）
  - error: prob_up - actual_up（概率偏差）
  - correct: 方向是否正确
  - model_version / weights_hash / config_hash: 参数指纹，避免混用不同配置的样本
  - source: live | backtest

微调因子：
  bias = mean(error | 同 model_version)，从概率里减去（shrinkage 向 0）
  样本不足时可用 backtest 同版本结果补充。
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("data.pred_log")

SCHEMA = """
CREATE TABLE IF NOT EXISTS pred_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bar_ts INTEGER NOT NULL,
  pred_at REAL NOT NULL,
  period TEXT NOT NULL DEFAULT '5m',
  prob_up REAL NOT NULL,
  direction TEXT NOT NULL,
  actual_up INTEGER,
  error REAL,
  correct INTEGER,
  model_version TEXT,
  weights_hash TEXT,
  config_hash TEXT,
  source TEXT NOT NULL DEFAULT 'live',
  meta_json TEXT,
  UNIQUE(bar_ts, period, model_version, source)
);
CREATE INDEX IF NOT EXISTS idx_pred_log_ts ON pred_log(bar_ts);
CREATE INDEX IF NOT EXISTS idx_pred_log_ver ON pred_log(model_version, source);
"""


def _candidate_paths() -> List[Path]:
    from data.history_store import find_db_path

    out: List[Path] = []
    p = find_db_path()
    if p is not None:
        out.append(p)
    root = Path(__file__).resolve().parents[1]
    out.append(root / "runtime_cache" / "pred_log.db")
    out.append(Path("runtime_cache/pred_log.db"))
    out.append(Path("okx_history/bars.db"))
    # unique preserve order
    seen, uniq = set(), []
    for x in out:
        s = str(x.resolve()) if x.exists() or x.parent.exists() else str(x)
        if s in seen:
            continue
        seen.add(s)
        uniq.append(Path(s) if Path(s).is_absolute() else x)
    return uniq


def get_pred_log_path() -> Path:
    for p in _candidate_paths():
        try:
            if p.exists():
                return p.resolve()
        except Exception:
            continue
    # 默认新建 runtime_cache
    root = Path(__file__).resolve().parents[1] / "runtime_cache" / "pred_log.db"
    root.parent.mkdir(parents=True, exist_ok=True)
    return root


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    path = path or get_pred_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
    conn.execute("PRAGMA busy_timeout=8000")
    conn.executescript(SCHEMA)
    return conn


def fingerprint(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def current_model_version() -> Tuple[str, str, str]:
    """返回 (model_version, weights_hash, config_hash)。"""
    parts = []
    weights_hash = "none"
    try:
        from models.weights import WeightStore

        w = WeightStore().get()
        weights_hash = fingerprint(w.get("engine") or {})
        parts.append(f"w:{weights_hash}")
    except Exception:
        parts.append("w:na")
    try:
        from models.ensemble import EnsembleModel

        m = EnsembleModel.load()
        if m.is_ready():
            meta = m.meta or {}
            parts.append(f"ens:{(meta.get('trained_at') or 'x')[:19]}")
        else:
            parts.append("ens:off")
    except Exception:
        parts.append("ens:na")
    try:
        from factors.registry import FactorRegistry

        en = FactorRegistry().list_enabled()
        names = sorted([x.get("name") or "" for x in en])[:20]
        parts.append(f"f:{fingerprint(names)}")
    except Exception:
        parts.append("f:na")
    ver = "|".join(parts)
    cfg = fingerprint({"ver": ver, "binary": True, "bar": "5m"})
    return ver[:120], weights_hash, cfg


def record_prediction(
    *,
    bar_ts: int,
    prob_up: float,
    direction: str,
    actual_up: Optional[int] = None,
    period: str = "5m",
    source: str = "live",
    meta: Optional[Dict[str, Any]] = None,
    model_version: Optional[str] = None,
) -> None:
    ver, wh, ch = current_model_version()
    if model_version:
        ver = model_version
    err = None
    correct = None
    if actual_up is not None:
        err = float(prob_up) - float(actual_up)
        pred_up = 1 if direction == "UP" else 0
        correct = 1 if pred_up == int(actual_up) else 0
    try:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO pred_log(
                  bar_ts, pred_at, period, prob_up, direction, actual_up, error, correct,
                  model_version, weights_hash, config_hash, source, meta_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(bar_ts, period, model_version, source) DO UPDATE SET
                  pred_at=excluded.pred_at,
                  prob_up=excluded.prob_up,
                  direction=excluded.direction,
                  actual_up=COALESCE(excluded.actual_up, pred_log.actual_up),
                  error=COALESCE(excluded.error, pred_log.error),
                  correct=COALESCE(excluded.correct, pred_log.correct),
                  meta_json=excluded.meta_json
                """,
                (
                    int(bar_ts),
                    time.time(),
                    period,
                    float(prob_up),
                    direction,
                    actual_up,
                    err,
                    correct,
                    ver,
                    wh,
                    ch,
                    source,
                    json.dumps(meta or {}, ensure_ascii=False),
                ),
            )
            conn.commit()
    except Exception as e:
        logger.warning("pred_log write fail: %s", e)


def settle_bar(
    bar_ts: int,
    actual_up: int,
    period: str = "5m",
    source: str = "live",
) -> int:
    """K 线闭合后回填实际涨跌。返回更新行数。"""
    try:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT id, prob_up, direction FROM pred_log WHERE bar_ts=? AND period=? AND source=? AND actual_up IS NULL",
                (int(bar_ts), period, source),
            ).fetchall()
            n = 0
            for id_, prob, direction in rows:
                err = float(prob) - float(actual_up)
                pred_up = 1 if direction == "UP" else 0
                correct = 1 if pred_up == int(actual_up) else 0
                conn.execute(
                    "UPDATE pred_log SET actual_up=?, error=?, correct=? WHERE id=?",
                    (int(actual_up), err, correct, id_),
                )
                n += 1
            conn.commit()
            return n
    except Exception as e:
        logger.warning("settle fail: %s", e)
        return 0


def compute_bias(
    *,
    min_n: int = 40,
    use_backtest_fill: bool = True,
    max_abs: float = 0.12,
    shrink: float = 0.5,
    same_version_only: bool = True,
) -> Dict[str, Any]:
    """
    概率偏差微调：bias ≈ shrink * mean(prob_up - actual_up)
    应用：p' = clip(p - bias)

    参数指纹不同时默认只统计当前 model_version，避免混参。
    实盘样本 < min_n 时可用同版本 backtest 行填充。
    """
    ver, _, _ = current_model_version()
    try:
        with _connect() as conn:
            if same_version_only:
                live = conn.execute(
                    "SELECT error, correct FROM pred_log WHERE actual_up IS NOT NULL AND source='live' AND model_version=? ORDER BY bar_ts DESC LIMIT 500",
                    (ver,),
                ).fetchall()
            else:
                live = conn.execute(
                    "SELECT error, correct FROM pred_log WHERE actual_up IS NOT NULL AND source='live' ORDER BY bar_ts DESC LIMIT 500"
                ).fetchall()

            rows = list(live)
            filled_bt = 0
            if use_backtest_fill and len(rows) < min_n:
                need = min_n - len(rows)
                if same_version_only:
                    bt = conn.execute(
                        "SELECT error, correct FROM pred_log WHERE actual_up IS NOT NULL AND source='backtest' AND model_version=? ORDER BY bar_ts DESC LIMIT ?",
                        (ver, need * 2),
                    ).fetchall()
                else:
                    bt = conn.execute(
                        "SELECT error, correct FROM pred_log WHERE actual_up IS NOT NULL AND source='backtest' ORDER BY bar_ts DESC LIMIT ?",
                        (need * 2,),
                    ).fetchall()
                rows = rows + list(bt[:need])
                filled_bt = min(need, len(bt))

            if len(rows) < max(15, min_n // 3):
                return {
                    "ok": True,
                    "bias": 0.0,
                    "n": len(rows),
                    "n_live": len(live),
                    "n_backtest_fill": filled_bt,
                    "accuracy": None,
                    "model_version": ver,
                    "reason": "insufficient",
                }

            errors = [float(r[0]) for r in rows if r[0] is not None]
            corrects = [int(r[1]) for r in rows if r[1] is not None]
            mean_err = sum(errors) / len(errors) if errors else 0.0
            bias = max(-max_abs, min(max_abs, shrink * mean_err))
            acc = sum(corrects) / len(corrects) if corrects else None
            return {
                "ok": True,
                "bias": float(bias),
                "raw_mean_error": float(mean_err),
                "n": len(rows),
                "n_live": len(live),
                "n_backtest_fill": filled_bt,
                "accuracy": float(acc) if acc is not None else None,
                "model_version": ver,
                "shrink": shrink,
            }
    except Exception as e:
        logger.warning("compute_bias fail: %s", e)
        return {"ok": False, "bias": 0.0, "error": str(e)}


def apply_bias(prob_up: float, bias: float) -> float:
    return float(min(0.95, max(0.05, float(prob_up) - float(bias))))


def summary(limit: int = 20) -> Dict[str, Any]:
    ver, _, _ = current_model_version()
    bias = compute_bias()
    try:
        with _connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM pred_log").fetchone()[0]
            settled = conn.execute("SELECT COUNT(*) FROM pred_log WHERE actual_up IS NOT NULL").fetchone()[0]
            recent = conn.execute(
                "SELECT bar_ts, direction, prob_up, actual_up, correct, source FROM pred_log ORDER BY bar_ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return {
            "ok": True,
            "path": str(get_pred_log_path()),
            "total": total,
            "settled": settled,
            "model_version": ver,
            "bias": bias,
            "recent": [
                {
                    "bar_ts": r[0],
                    "direction": r[1],
                    "prob_up": r[2],
                    "actual_up": r[3],
                    "correct": r[4],
                    "source": r[5],
                }
                for r in recent
            ],
        }
    except Exception as e:
        return {"ok": False, "error": str(e), "bias": bias}
