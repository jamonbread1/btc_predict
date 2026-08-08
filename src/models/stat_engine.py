"""统计引擎：current_return_z 分桶概率模型（非参数）。

做法：把「最近一根 bar 收益率相对其滚动窗口均值/标准差的 z 分数」分桶，
统计每个桶历史上「下一根上涨」的经验概率（Beta 平滑）。
- 优点：无需训练、可解释、样本量直接可读（样本/命中数如实展示）
- 局限：单因子一阶统计，期望值接近 50%，不承诺超额收益；卡片上的
  「预期准确率」是测试集（样本外）真实统计，不是收益保证。

产物.json 原子写，加载走 mtime 缓存（与模型注册中心同模式）。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.config import get_config

ARTIFACT = Path("models_saved/stat_engine.json")
_lock = threading.RLock()
_cache: Dict[str, Any] = {"mtime": -1.0, "engine": None}


class StatBucketEngine:
    name = "统计引擎"
    factor_name = "current_return_z"

    def __init__(self, config=None):
        cfg = (config or get_config()).get_section("engines") or {}
        sc = cfg.get("stat", {}) or {}
        self.n_buckets = int(sc.get("bucket_count", 10))
        self.z_window = int(sc.get("z_window", 288))
        self.smooth_k = float(sc.get("smooth_k", 2.0))
        self.min_bucket_samples = int(sc.get("min_bucket_samples", 30))
        self.min_samples = int(sc.get("min_samples", 500))

        # 拟合态
        self.fitted_ = False
        self.n_fitted = 0
        self.edges_: list = []
        self.bucket_probs_: list = []   # 每桶 P(up next bar)
        self.bucket_counts_: list = []
        self.bucket_hits_: list = []
        self.global_p_up: float = 0.5
        self.abs_z_pct_x: list = []     # 强度分位插值点（0..100）
        self.abs_z_pct_v: list = []     # 对应 |z| 值
        self.z_window_used = self.z_window
        self.oos_: Dict[str, Any] = {}

    # ---------------------------------------------------------------- factor
    @staticmethod
    def compute_z(close: pd.Series, window: int) -> pd.Series:
        ret = close.astype(float).pct_change()
        minp = max(20, window // 6)
        mu = ret.rolling(window, min_periods=minp).mean()
        sd = ret.rolling(window, min_periods=minp).std()
        return (ret - mu) / (sd + 1e-12)

    # ------------------------------------------------------------------- fit
    def fit(self, df_train: pd.DataFrame) -> "StatBucketEngine":
        close = pd.to_numeric(df_train["close"], errors="coerce")
        z = self.compute_z(close, self.z_window)
        y_up = (close.shift(-1) > close).astype(float)
        mask = z.notna() & y_up.notna()
        z_v = z[mask].to_numpy()
        y_v = y_up[mask].to_numpy()
        if len(z_v) < self.min_samples:
            raise ValueError(f"统计引擎样本不足: {len(z_v)} < {self.min_samples}")

        qs = np.linspace(0, 1, self.n_buckets + 1)[1:-1]
        edges = np.quantile(z_v, qs).tolist()
        binned = np.digitize(z_v, edges)
        k = self.smooth_k
        probs, counts, hits = [], [], []
        for b in range(self.n_buckets):
            m = binned == b
            n = int(m.sum())
            up = int(y_v[m].sum())
            # Beta(k,k) 平滑：小样本桶自动向 0.5 收缩
            p = (up + k) / (n + 2 * k)
            probs.append(float(p))
            counts.append(n)
            hits.append(up)
        self.edges_ = [float(e) for e in edges]
        self.bucket_probs_ = probs
        self.bucket_counts_ = counts
        self.bucket_hits_ = hits
        self.global_p_up = float(y_v.mean())
        pct_x = np.linspace(0, 100, 26)
        self.abs_z_pct_x = pct_x.tolist()
        self.abs_z_pct_v = np.percentile(np.abs(z_v), pct_x).tolist()
        self.n_fitted = len(z_v)
        self.fitted_ = True
        return self

    # -------------------------------------------------------------- inference
    def _p_up_series(self, df: pd.DataFrame) -> pd.Series:
        z = self.compute_z(pd.to_numeric(df["close"], errors="coerce"), self.z_window)
        binned = np.digitize(z.fillna(0.0).to_numpy(), self.edges_)
        probs = np.asarray(self.bucket_probs_, dtype=float)
        p = probs[np.clip(binned, 0, len(probs) - 1)]
        p = pd.Series(p, index=df.index)
        p[z.isna()] = np.nan
        return p

    def predict_proba_up(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("统计引擎未拟合")
        return self._p_up_series(df).to_numpy()

    def predict_one(self, df_tail: pd.DataFrame) -> Optional[Dict[str, Any]]:
        if not self.fitted_ or df_tail is None or df_tail.empty:
            return None
        close = pd.to_numeric(df_tail["close"], errors="coerce")
        z = self.compute_z(close, self.z_window)
        z_now = float(z.iloc[-1]) if len(z) else float("nan")
        if not np.isfinite(z_now):
            return None
        b = int(np.digitize([z_now], self.edges_)[0])
        p_up = float(self.bucket_probs_[b])
        strength = float(np.interp(abs(z_now), self.abs_z_pct_v, self.abs_z_pct_x)) \
            if self.abs_z_pct_v else 0.0
        return {
            "engine": "stat",
            "z": round(z_now, 4),
            "bucket": b,
            "prob_up": p_up,
            "prob_down": 1.0 - p_up,
            "direction": "UP" if p_up >= 0.5 else "DOWN",
            "strength_pct": round(strength, 2),
            "bucket_n": int(self.bucket_counts_[b]) if b < len(self.bucket_counts_) else 0,
        }

    # -------------------------------------------------------------- evaluate
    def evaluate(self, df: pd.DataFrame) -> Dict[str, Any]:
        if not self.fitted_:
            return {}
        close = pd.to_numeric(df["close"], errors="coerce")
        p = self._p_up_series(df)
        y_up = (close.shift(-1) > close).astype(float)
        mask = p.notna() & y_up.notna()
        if int(mask.sum()) == 0:
            return {}
        pred_up = (p[mask] >= 0.5).to_numpy()
        actual_up = (y_up[mask] > 0.5).to_numpy()
        hits = int((pred_up == actual_up).sum())
        n = int(mask.sum())
        return {
            "horizon_bars": 1,
            "n": n,
            "hits": hits,
            "acc": round(hits / n, 4) if n else None,
            "avg_edge": round(float(np.abs(p[mask] - 0.5).mean()), 4),
        }

    # -------------------------------------------------------------- artifact
    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "factor": self.factor_name,
            "n_buckets": self.n_buckets,
            "z_window": self.z_window,
            "smooth_k": self.smooth_k,
            "edges": self.edges_,
            "bucket_probs": self.bucket_probs_,
            "bucket_counts": self.bucket_counts_,
            "bucket_hits": self.bucket_hits_,
            "global_p_up": self.global_p_up,
            "abs_z_pct_x": self.abs_z_pct_x,
            "abs_z_pct_v": self.abs_z_pct_v,
            "n_fitted": self.n_fitted,
            "oos": self.oos_,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any], config=None) -> "StatBucketEngine":
        eng = cls(config)
        eng.n_buckets = int(d.get("n_buckets", eng.n_buckets))
        eng.z_window = int(d.get("z_window", eng.z_window))
        eng.smooth_k = float(d.get("smooth_k", eng.smooth_k))
        eng.edges_ = list(d.get("edges", []))
        eng.bucket_probs_ = list(d.get("bucket_probs", []))
        eng.bucket_counts_ = list(d.get("bucket_counts", []))
        eng.bucket_hits_ = list(d.get("bucket_hits", []))
        eng.global_p_up = float(d.get("global_p_up", 0.5))
        eng.abs_z_pct_x = list(d.get("abs_z_pct_x", []))
        eng.abs_z_pct_v = list(d.get("abs_z_pct_v", []))
        eng.n_fitted = int(d.get("n_fitted", 0))
        eng.oos_ = dict(d.get("oos", {}))
        eng.fitted_ = bool(eng.bucket_probs_) and len(eng.bucket_probs_) == eng.n_buckets
        return eng

    def save(self, oos: Optional[Dict[str, Any]] = None) -> Path:
        import os
        if oos is not None:
            self.oos_ = dict(oos)
        ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["saved_at"] = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        tmp = ARTIFACT.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, ARTIFACT)
        return ARTIFACT

    @classmethod
    def load(cls, path: Path = ARTIFACT, config=None) -> Optional["StatBucketEngine"]:
        if not path.exists():
            return None
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            eng = cls.from_dict(d, config)
            return eng if eng.fitted_ else None
        except Exception:
            return None

    @classmethod
    def load_cached(cls, path: Path = ARTIFACT, config=None) -> Optional["StatBucketEngine"]:
        with _lock:
            try:
                mtime = path.stat().st_mtime
            except OSError:
                return _cache.get("engine")
            if _cache.get("engine") is not None and mtime == _cache.get("mtime"):
                return _cache["engine"]
            eng = cls.load(path, config)
            _cache["engine"] = eng
            _cache["mtime"] = mtime
            return eng
