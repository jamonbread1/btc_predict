"""自动因子挖掘：候选因子生成 → RankIC 评估 → factor_library 入库 → 优质因子自动注入特征矩阵。

与因子引擎共享 OP_REGISTRY：挖掘评估与在线计算是同一份实现，所见即所得。
目标 = 下一根 5m 收益率（与 target.forward_periods=1 的单根预测口径对齐）。

激活条件（防过拟合的最低门槛）：
- |RankIC_oos| >= mining.ic_threshold（OOS 段 = 时间序后 30%，不参与筛选再确认也无意义，
  这里直接用 OOS 激活；更严的做法是多窗口滚动 IC，留作后续）
- 训练段（前 70%）与 OOS 段 IC 同号，保证方向稳定
- OOS 样本数充足
被激活的因子由 FactorEngine 以 mf_<expr_id8> 列名注入特征矩阵；
ic_oos < 0 的因子列取负，使全部 mined 因子方向统一为"值大 → 看多下一根"。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import get_config

DEFAULT_DB = Path("okx_history/bars.db")

DEFAULT_MINING_CFG = {
    "enabled": True,
    "lookback_rows": 40000,
    "oos_frac": 0.30,
    "ic_threshold": 0.015,
    "min_oos_samples": 3000,
    "max_active": 10,
}


# ------------------------------------------------------------------ 算子库
def _roll(s: pd.Series, n: int) -> pd.core.window.Rolling:
    return s.rolling(n, min_periods=max(4, n // 3))


def _zscore(s: pd.Series, n: int) -> pd.Series:
    r = _roll(s, n)
    return (s - r.mean()) / (r.std() + 1e-12)


def _rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = _roll(d.clip(lower=0.0), n).mean()
    dn = _roll((-d).clip(lower=0.0), n).mean()
    return up / (up + dn + 1e-12) - 0.5


def _mk_ctx(df: pd.DataFrame) -> Dict[str, pd.Series]:
    c = df["close"].astype(float)
    v = df["volume"].astype(float) if "volume" in df.columns else pd.Series(1.0, index=df.index)
    hi = df["high"].astype(float) if "high" in df.columns else c
    lo = df["low"].astype(float) if "low" in df.columns else c
    return {"c": c, "v": v, "hi": hi, "lo": lo, "ret1": c.pct_change()}


# 每个算子: (标签模板, 参数网格, 计算函数(ctx, **params) -> Series)
OPS: Dict[str, Tuple[str, List[Dict[str, int]], Callable[..., pd.Series]]] = {
    "ret_n":      ("{n}根动量", [{"n": n} for n in (4, 8, 12, 24, 48, 96, 288)],
                   lambda ctx, n: ctx["c"].pct_change(n)),
    "retz_n":     ("收益z({n})", [{"n": n} for n in (12, 24, 48, 96, 288)],
                   lambda ctx, n: _zscore(ctx["ret1"], n)),
    "ma_gap_n":   ("均线偏离({n})", [{"n": n} for n in (12, 24, 48, 96, 288)],
                   lambda ctx, n: ctx["c"] / (_roll(ctx["c"], n).mean() + 1e-12) - 1.0),
    "ema_gap":    ("EMA{fast}/{slow}", [{"fast": f, "slow": s} for f, s in ((8, 24), (12, 48), (24, 96), (48, 288))],
                   lambda ctx, fast, slow: ctx["c"].ewm(span=fast, min_periods=4).mean()
                   / (ctx["c"].ewm(span=slow, min_periods=4).mean() + 1e-12) - 1.0),
    "vol_z_n":    ("量能z({n})", [{"n": n} for n in (12, 24, 48, 96)],
                   lambda ctx, n: _zscore(ctx["v"], n)),
    "vol_ratio_n": ("量比({n})", [{"n": n} for n in (12, 24, 48)],
                    lambda ctx, n: ctx["v"] / (_roll(ctx["v"], n).mean() + 1e-12) - 1.0),
    "range_z_n":  ("区间z({n})", [{"n": n} for n in (12, 24, 48, 96)],
                   lambda ctx, n: _zscore((ctx["hi"] - ctx["lo"]) / (ctx["c"] + 1e-12), n)),
    "pos_n":      ("区间位置({n})", [{"n": n} for n in (12, 24, 48, 96, 288)],
                   lambda ctx, n: (ctx["c"] - _roll(ctx["lo"], n).min())
                   / (_roll(ctx["hi"], n).max() - _roll(ctx["lo"], n).min() + 1e-12) * 2.0 - 1.0),
    "rsi_n":      ("RSI({n})", [{"n": n} for n in (6, 12, 24)],
                   lambda ctx, n: _rsi(ctx["c"], n)),
    "autocorr_n": ("自相关({n})", [{"n": n} for n in (24, 48, 96)],
                   lambda ctx, n: ctx["ret1"].rolling(n, min_periods=max(8, n // 3)).corr(ctx["ret1"].shift(1))),
    "skew_n":     ("偏度({n})", [{"n": n} for n in (48, 96, 288)],
                   lambda ctx, n: _roll(ctx["ret1"], n).skew()),
    "kurt_n":     ("峰度({n})", [{"n": n} for n in (48, 96, 288)],
                   lambda ctx, n: _roll(ctx["ret1"], n).kurt()),
    "volu_px_n":  ("量价z({n})", [{"n": n} for n in (24, 48)],
                   lambda ctx, n: _zscore(ctx["v"] * ctx["ret1"].abs(), n)),
    "tod":        ("时段", [{}, {}],
                   lambda ctx, _i=[0]: None),   # 占位，下方特判（hour sin/cos 两个命题）
}

DDL = """
CREATE TABLE IF NOT EXISTS factor_library (
  expr_id   TEXT PRIMARY KEY,
  op        TEXT NOT NULL,
  params    TEXT NOT NULL,
  label     TEXT NOT NULL,
  ic_train  REAL,
  ic_oos    REAL,
  n_oos     INTEGER,
  status    TEXT NOT NULL DEFAULT 'cold',
  mined_at  INTEGER,
  updated_at INTEGER
)
"""


def compute_op(df: pd.DataFrame, op: str, params: Dict[str, Any]) -> pd.Series:
    """挖掘与在线共用的算子入口。输入按时间升序的 ohlcv 数据帧。"""
    ctx = _mk_ctx(df)
    if op == "tod":
        ts = pd.to_datetime(df["timestamp"])
        hour = ts.dt.hour + ts.dt.minute / 60.0
        ang = 2.0 * np.pi * hour / 24.0
        return pd.Series(np.sin(ang) if params.get("fn") == "sin" else np.cos(ang), index=df.index)
    label_t, _grid, fn = OPS[op]
    out = fn(ctx, **{k: v for k, v in params.items() if k != "fn"})
    return out.astype(float).replace([np.inf, -np.inf], np.nan)


def gen_candidates() -> List[Dict[str, Any]]:
    cands: List[Dict[str, Any]] = []
    for op, (label_t, grid, _fn) in OPS.items():
        if op == "tod":
            for fn_name in ("sin", "cos"):
                params = {"fn": fn_name}
                cands.append({"op": op, "params": params,
                              "label": f"时段{fn_name}", "expr_id": _expr_id(op, params)})
            continue
        for params in grid:
            cands.append({"op": op, "params": params,
                          "label": label_t.format(**params), "expr_id": _expr_id(op, params)})
    return cands


def _expr_id(op: str, params: Dict[str, Any]) -> str:
    raw = f"{op}:{json.dumps(params, sort_keys=True)}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _rank_ic(f: np.ndarray, t: np.ndarray) -> Tuple[float, int]:
    mask = np.isfinite(f) & np.isfinite(t)
    n = int(mask.sum())
    if n < 300:
        return float("nan"), n
    fr = pd.Series(f[mask]).rank().to_numpy()
    tr = pd.Series(t[mask]).rank().to_numpy()
    fs, ts = fr.std(), tr.std()
    if fs <= 1e-12 or ts <= 1e-12:
        return float("nan"), n
    fr = (fr - fr.mean()) / fs
    tr = (tr - tr.mean()) / ts
    return float(np.mean(fr * tr)), n


class FactorMiner:
    def __init__(self, config=None, db_path: str = str(DEFAULT_DB)):
        self.config = config or get_config()
        mc = self.config.get_section("mining") or {}
        self.cfg = {**DEFAULT_MINING_CFG, **mc}
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(DDL)
        return conn

    def _load_ohlcv(self) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql(
                "SELECT ts, open, high, low, close, volume FROM ohlcv "
                "ORDER BY ts DESC LIMIT ?",
                conn, params=(int(self.cfg["lookback_rows"]),))
        df = df.sort_values("ts").reset_index(drop=True)
        df["timestamp"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_localize(None)
        return df

    def mine(self, progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, Any]:
        t0 = time.time()
        df = self._load_ohlcv()
        if len(df) < 5000:
            return {"status": "insufficient", "rows": len(df)}
        target = (df["close"].shift(-1) / (df["close"] + 1e-12) - 1.0).to_numpy(dtype=float)
        n = len(df)
        split = int(n * (1.0 - float(self.cfg["oos_frac"])))
        cands = gen_candidates()
        rows: List[Dict[str, Any]] = []
        now_iso = int(time.time())
        for i, c in enumerate(cands):
            try:
                f = compute_op(df, c["op"], c["params"]).to_numpy(dtype=float)
            except Exception:
                continue
            ic_tr, _ = _rank_ic(f[:split], target[:split])
            ic_oos, n_oos = _rank_ic(f[split:], target[split:])
            if not np.isfinite(ic_oos) or not np.isfinite(ic_tr):
                continue
            active = (abs(ic_oos) >= float(self.cfg["ic_threshold"])
                      and ic_tr * ic_oos > 0
                      and n_oos >= int(self.cfg["min_oos_samples"]))
            rows.append({
                "expr_id": c["expr_id"], "op": c["op"],
                "params": json.dumps(c["params"], sort_keys=True), "label": c["label"],
                "ic_train": round(float(ic_tr), 5), "ic_oos": round(float(ic_oos), 5),
                "n_oos": n_oos, "status": "active" if active else "cold",
                "mined_at": now_iso, "updated_at": now_iso,
            })
            if progress:
                progress(i + 1, len(cands))
        if not rows:
            return {"status": "no_result", "rows": len(df)}
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO factor_library (expr_id, op, params, label, ic_train, ic_oos,"
                " n_oos, status, mined_at, updated_at) VALUES"
                " (:expr_id, :op, :params, :label, :ic_train, :ic_oos, :n_oos, :status,"
                " :mined_at, :updated_at)"
                " ON CONFLICT(expr_id) DO UPDATE SET ic_train=excluded.ic_train,"
                " ic_oos=excluded.ic_oos, n_oos=excluded.n_oos, status=excluded.status,"
                " updated_at=excluded.updated_at",
                rows)
            conn.commit()
            total = conn.execute("SELECT COUNT(*) FROM factor_library").fetchone()[0]
        n_active = sum(1 for r in rows if r["status"] == "active")
        top = sorted(rows, key=lambda r: -abs(r["ic_oos"]))[:5]
        return {
            "status": "ok", "rows": len(df), "evaluated": len(rows),
            "active": n_active, "cold": len(rows) - n_active, "library_total": total,
            "elapsed_s": round(time.time() - t0, 1),
            "top": [{"label": r["label"], "ic_oos": r["ic_oos"], "status": r["status"]} for r in top],
        }

    def active_factors(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """FactorEngine 调：读已激活因子（按 |ic_oos| 降序）。"""
        lim = int(limit or self.cfg["max_active"])
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "SELECT expr_id, op, params, label, ic_oos FROM factor_library"
                    " WHERE status='active' ORDER BY abs(ic_oos) DESC LIMIT ?", (lim,))
                out = []
                for expr_id, op, params, label, ic_oos in cur.fetchall():
                    out.append({"expr_id": expr_id, "op": op,
                                "params": json.loads(params), "label": label,
                                "ic_oos": float(ic_oos)})
                return out
        except Exception:
            return []
