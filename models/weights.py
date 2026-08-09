"""可训练引擎/宏观权重。

优化点：
- 时间衰减：近期打分点权重更高
- 目标 = 衰减准确率 - λ * Brier - 极端权重惩罚
- 单引擎权重上限 0.50，避免一票否决
- 可选 softmax(AUC) 作为搜索先验中心
"""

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
        "momentum": 0.25,
        "volume": 0.15,
        "long_short": 0.20,
        "funding": 0.10,
        "polymarket": 0.30,
    },
    "meta": {"trained_at": None, "method": "default", "score": None},
}

MAX_ENGINE_WEIGHT = 0.50


def _normalize(d: Dict[str, float], max_w: float = MAX_ENGINE_WEIGHT) -> Dict[str, float]:
    clipped = {k: min(max_w, max(0.0, float(v))) for k, v in d.items()}
    s = sum(clipped.values()) or 1.0
    return {k: v / s for k, v in clipped.items()}


def _time_decay_weights(n: int, half_life: Optional[float] = None) -> np.ndarray:
    """指数时间衰减，最近样本权重=1。"""
    if n <= 1:
        return np.ones(1)
    hl = half_life if half_life and half_life > 0 else max(20.0, n / 4.0)
    age = np.arange(n)[::-1].astype(float)  # 0=最新
    w = np.exp(-np.log(2.0) * age / hl)
    return w / (w.mean() + 1e-12)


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
                    "macro": _normalize(mac, max_w=0.6),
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

    def set_manual(
        self,
        engine: Optional[Dict[str, float]] = None,
        macro: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        if engine:
            self.data["engine"] = _normalize({**self.data["engine"], **engine})
        if macro:
            self.data["macro"] = _normalize({**self.data["macro"], **macro}, max_w=0.6)
        self.data["meta"] = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "method": "manual",
            "score": self.data.get("meta", {}).get("score"),
        }
        self.save()
        return self.data

    @staticmethod
    def score_engines_on_history(
        df: pd.DataFrame,
        *,
        step: int = 8,
        min_hist: int = 100,
        max_points: int = 180,
    ) -> Dict[str, Any]:
        from predict.factor_engine import FactorEngine
        from predict.stat_engine import StatBucketEngine

        if df is None or len(df) < min_hist + 20:
            return {"ok": False, "error": f"样本不足 need>={min_hist + 20}"}

        work = df.copy()
        if "vol" not in work.columns and "volume" in work.columns:
            work["vol"] = work["volume"]
        if "confirm" not in work.columns:
            work["confirm"] = 1

        n = len(work)
        span = n - min_hist
        step = max(step, max(1, span // max(max_points, 1)))

        factor_eng = FactorEngine(bar="hist", lookback=min(400, n), use_registry=True)
        stat_eng = StatBucketEngine(bar="hist", lookback=min(1500, n), n_bins=4, min_bin_count=20)

        ensemble = None
        try:
            from models.ensemble import EnsembleModel

            ensemble = EnsembleModel.load()
            if not ensemble.is_ready():
                ensemble = None
        except Exception:
            ensemble = None

        f_list: List[float] = []
        s_list: List[float] = []
        e_list: List[float] = []
        m_list: List[float] = []
        y_list: List[int] = []

        close = work["close"].astype(float).values

        for i in range(min_hist, n - 1, step):
            sub = work.iloc[: i + 1]
            try:
                fp = float(factor_eng.predict(sub).prob_up)
            except Exception:
                fp = 0.5
            try:
                sp = float(stat_eng.predict(sub).prob_up)
            except Exception:
                sp = 0.5
            ep = 0.5
            if ensemble is not None:
                try:
                    ep, _ = ensemble.predict_proba_up(sub)
                    ep = float(ep)
                except Exception:
                    ep = 0.5
            ret = pd.Series(close[: i + 1]).pct_change()
            mom = float(ret.iloc[-5:].sum()) if len(ret) >= 5 else 0.0
            mp = float(np.clip(0.5 + 0.5 * np.tanh(mom * 40), 0.05, 0.95))

            y = 1 if close[i + 1] > close[i] else 0
            f_list.append(fp)
            s_list.append(sp)
            e_list.append(ep)
            m_list.append(mp)
            y_list.append(y)

        if len(y_list) < 40:
            return {"ok": False, "error": f"有效打分点不足 {len(y_list)}"}

        return {
            "ok": True,
            "n": len(y_list),
            "step": step,
            "factor": np.asarray(f_list, dtype=float),
            "stat": np.asarray(s_list, dtype=float),
            "ensemble": np.asarray(e_list, dtype=float),
            "macro": np.asarray(m_list, dtype=float),
            "y": np.asarray(y_list, dtype=int),
            "has_ensemble": ensemble is not None,
        }

    def train_from_engine_scores(self, scored: Dict[str, Any], trials: int = 200) -> Dict[str, Any]:
        if not scored.get("ok"):
            return scored
        f = scored["factor"]
        s = scored["stat"]
        e = scored["ensemble"]
        m = scored["macro"]
        y = scored["y"].astype(int)
        has_ens = bool(scored.get("has_ensemble"))
        n = len(y)
        tw = _time_decay_weights(n)

        def _auc(p: np.ndarray) -> float:
            # 简化 AUC：按概率排序的 Wilcoxon
            order = np.argsort(p)
            ranks = np.empty(n, dtype=float)
            ranks[order] = np.arange(1, n + 1)
            pos = y == 1
            n_pos = pos.sum()
            n_neg = n - n_pos
            if n_pos == 0 or n_neg == 0:
                return 0.5
            return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

        # 各引擎单独 AUC → softmax 先验中心
        aucs = np.array([_auc(f), _auc(s), _auc(e) if has_ens else 0.5, _auc(m)])
        temp = 0.08
        logits = (aucs - 0.5) / temp
        logits = logits - logits.max()
        prior = np.exp(logits)
        prior = prior / prior.sum()
        if not has_ens:
            prior[2] = 0.0
            prior = prior / (prior.sum() + 1e-12)

        rng = np.random.default_rng(42)
        best = None
        best_score = -1e9
        best_acc = 0.0
        best_brier = 1.0

        for t in range(trials):
            if t < trials // 5:
                # 前 20%：先验附近扰动
                noise = rng.normal(0, 0.08, size=4)
                w = np.clip(prior + noise, 0.02, MAX_ENGINE_WEIGHT)
            else:
                if has_ens:
                    w = rng.dirichlet(np.ones(4) * 1.2)
                else:
                    w3 = rng.dirichlet(np.ones(3) * 1.2)
                    w = np.array([w3[0], w3[1], 0.0, w3[2]])
                w = np.clip(w, 0.0, MAX_ENGINE_WEIGHT)
            w = w / (w.sum() + 1e-12)

            p = w[0] * f + w[1] * s + w[2] * e + w[3] * m
            p = np.clip(p, 1e-4, 1 - 1e-4)
            pred = (p >= 0.5).astype(int)
            # 时间衰减准确率
            acc = float(np.average(pred == y, weights=tw))
            brier = float(np.average((p - y) ** 2, weights=tw))
            ent = -float(np.sum(w * np.log(w + 1e-12)))
            # 目标：高准确、低 Brier、适度分散
            score = acc - 0.35 * brier + 0.015 * ent
            if score > best_score:
                best_score = score
                best_acc = acc
                best_brier = brier
                best = {
                    "factor": float(w[0]),
                    "stat": float(w[1]),
                    "ensemble": float(w[2]),
                    "macro": float(w[3]),
                }

        if best is None:
            return {"ok": False, "error": "search failed"}

        self.data["engine"] = _normalize(best)
        self.data["meta"] = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "method": "decayed_brier_dirichlet",
            "score": round(float(best_acc), 4),
            "brier": round(float(best_brier), 4),
            "n": int(n),
            "step": int(scored.get("step") or 0),
            "has_ensemble": has_ens,
            "prior_aucs": {
                "factor": round(float(aucs[0]), 4),
                "stat": round(float(aucs[1]), 4),
                "ensemble": round(float(aucs[2]), 4),
                "macro": round(float(aucs[3]), 4),
            },
        }
        self.save()
        logger.info(
            "weights trained acc=%.3f brier=%.3f eng=%s n=%d",
            best_acc, best_brier, best, n,
        )
        return {
            "ok": True,
            "engine": self.data["engine"],
            "accuracy": float(best_acc),
            "brier": float(best_brier),
            "n": int(n),
            "has_ensemble": has_ens,
        }

    def train_on_history(
        self,
        df: pd.DataFrame,
        factor_scores: Optional[np.ndarray] = None,
        stat_scores: Optional[np.ndarray] = None,
        ens_scores: Optional[np.ndarray] = None,
        macro_scores: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if factor_scores is None and stat_scores is None:
            scored = self.score_engines_on_history(
                df, **{k: kwargs[k] for k in ("step", "min_hist", "max_points") if k in kwargs}
            )
            return self.train_from_engine_scores(scored)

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

        f, s, e, m = pad(factor_scores), pad(stat_scores), pad(ens_scores), pad(macro_scores)
        scored = {
            "ok": True,
            "n": n,
            "step": 1,
            "factor": f,
            "stat": s,
            "ensemble": e,
            "macro": m,
            "y": y,
            "has_ensemble": ens_scores is not None,
        }
        return self.train_from_engine_scores(scored)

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
        pm = bundle.get("polymarket") or {}
        themes = pm.get("signals") or {}
        if themes and isinstance(themes, dict):
            theme_vals = []
            for key in ("btc_price", "fed_macro", "crypto_policy", "geopolitics"):
                t = themes.get(key) or {}
                if isinstance(t, dict) and t.get("signal") is not None:
                    theme_vals.append(float(t["signal"]))
            if theme_vals:
                mapping["polymarket"] = float(np.mean(theme_vals))

        for k, sig in mapping.items():
            if sig is None:
                continue
            wk = float(w.get(k, 0))
            score += wk * float(sig)
            total_w += wk
        if total_w <= 1e-9:
            return float(bundle.get("composite_score") or 0.0)
        return float(np.clip(score / total_w, -1.0, 1.0))
