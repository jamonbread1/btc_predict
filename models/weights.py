"""可训练引擎/宏观权重，持久化到 runtime_cache/engine_weights.json。"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("models.weights")
WEIGHT_PATH = Path(__file__).resolve().parents[1] / "runtime_cache" / "engine_weights.json"

DEFAULT_WEIGHTS = {
    "engine": {
        "factor": 0.35,
        "stat": 0.30,
        "ensemble": 0.20,
        "macro": 0.15,
    },
    "macro": {
        "momentum": 0.30,
        "volume": 0.20,
        "long_short": 0.25,
        "funding": 0.10,
        "polymarket": 0.15,
    },
    "meta": {"trained_at": None, "method": "default", "score": None},
}


def _normalize(d: Dict[str, float]) -> Dict[str, float]:
    s = sum(max(0.0, float(v)) for v in d.values()) or 1.0
    return {k: max(0.0, float(v)) / s for k, v in d.items()}


class WeightStore:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or WEIGHT_PATH
        self.data = self._load()

    def _load(self) -> Dict[str, Any]:
        if self.path.exists():
            try:
                obj = json.loads(self.path.read_text(encoding="utf-8"))
                eng = {**DEFAULT_WEIGHTS["engine"], **(obj.get("engine") or {})}
                mac = {**DEFAULT_WEIGHTS["macro"], **(obj.get("macro") or {})}
                return {
                    "engine": _normalize(eng),
                    "macro": _normalize(mac),
                    "meta": obj.get("meta") or dict(DEFAULT_WEIGHTS["meta"]),
                }
            except Exception as e:
                logger.warning("weight load fail: %s", e)
        return {
            "engine": dict(DEFAULT_WEIGHTS["engine"]),
            "macro": dict(DEFAULT_WEIGHTS["macro"]),
            "meta": dict(DEFAULT_WEIGHTS["meta"]),
        }

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    def get(self) -> Dict[str, Any]:
        return self.data

    def set_manual(self, engine: Optional[Dict[str, float]] = None, macro: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        if engine:
            self.data["engine"] = _normalize({**self.data["engine"], **engine})
        if macro:
            self.data["macro"] = _normalize({**self.data["macro"], **macro})
        self.data["meta"] = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "method": "manual",
            "score": self.data.get("meta", {}).get("score"),
        }
        self.save()
        return self.data

    def train_on_history(
        self,
        df: pd.DataFrame,
        factor_scores: Optional[np.ndarray] = None,
        stat_scores: Optional[np.ndarray] = None,
        ens_scores: Optional[np.ndarray] = None,
        macro_scores: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """网格搜索引擎权重，最大化方向准确率（下一根涨跌）。"""
        if df is None or len(df) < 80:
            return {"ok": False, "error": "样本不足"}

        close = df["close"].astype(float).values
        y = (close[1:] > close[:-1]).astype(int)
        n = len(y)

        def pad(arr: Optional[np.ndarray]) -> np.ndarray:
            if arr is None:
                return np.full(n, 0.5)
            a = np.asarray(arr, dtype=float)
            if len(a) >= n + 1:
                a = a[: n + 1]
            if len(a) == n + 1:
                a = a[:-1]
            if len(a) < n:
                a = np.concatenate([np.full(n - len(a), 0.5), a])
            return a[:n]

        f = pad(factor_scores)
        s = pad(stat_scores)
        e = pad(ens_scores)
        m = pad(macro_scores)

        grid = [0.1, 0.2, 0.3, 0.4, 0.5]
        best = None
        best_acc = -1.0
        # 简化：四元组归一化网格抽样
        rng = np.random.default_rng(42)
        trials = 80
        for _ in range(trials):
            w = rng.dirichlet(np.ones(4))
            p = w[0] * f + w[1] * s + w[2] * e + w[3] * m
            pred = (p >= 0.5).astype(int)
            acc = float((pred == y).mean())
            if acc > best_acc:
                best_acc = acc
                best = {"factor": float(w[0]), "stat": float(w[1]), "ensemble": float(w[2]), "macro": float(w[3])}

        if best is None:
            return {"ok": False, "error": "search failed"}

        self.data["engine"] = _normalize(best)
        self.data["meta"] = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "method": "dirichlet_grid",
            "score": round(best_acc, 4),
            "n": int(n),
        }
        self.save()
        logger.info("weights trained acc=%.3f eng=%s", best_acc, best)
        return {"ok": True, "engine": self.data["engine"], "accuracy": best_acc, "n": n}

    def blend_probs(
        self,
        factor_p: float,
        stat_p: float,
        ensemble_p: Optional[float],
        macro_score: float,
    ) -> Tuple[float, Dict[str, float]]:
        w = self.data["engine"]
        macro_p = float(np.clip(0.5 + 0.5 * macro_score, 0.05, 0.95))
        parts = {
            "factor": float(factor_p),
            "stat": float(stat_p),
            "ensemble": float(ensemble_p) if ensemble_p is not None else 0.5,
            "macro": macro_p,
        }
        # 若 ensemble 未就绪，把权重并到 factor/stat
        ww = dict(w)
        if ensemble_p is None:
            extra = ww.get("ensemble", 0)
            ww["ensemble"] = 0.0
            ww["factor"] = ww.get("factor", 0) + extra * 0.6
            ww["stat"] = ww.get("stat", 0) + extra * 0.4
            ww = _normalize(ww)
        p = sum(ww[k] * parts[k] for k in parts)
        return float(np.clip(p, 0.05, 0.95)), ww

    def macro_score_from_bundle(self, bundle: Dict[str, Any]) -> float:
        w = self.data["macro"]
        score = 0.0
        total_w = 0.0
        mapping = {
            "momentum": (bundle.get("momentum") or {}).get("signal"),
            "volume": (bundle.get("volume") or {}).get("signal"),
            "long_short": (bundle.get("long_short") or {}).get("signal"),
            "funding": (bundle.get("funding") or {}).get("signal"),
            "polymarket": (bundle.get("polymarket") or {}).get("signal"),
        }
        for k, sig in mapping.items():
            if sig is None:
                continue
            wk = float(w.get(k, 0))
            score += wk * float(sig)
            total_w += wk
        if total_w <= 1e-9:
            return float(bundle.get("composite_score") or 0.0)
        return float(np.clip(score / total_w, -1.0, 1.0))
