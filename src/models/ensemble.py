"""加权集成（WeightedEnsemble 为对外正式名，AdaptiveEnsemble 为别名）。

权重优化（替代旧的「val 准确率粗校准 + 子模型重复训练两次」）：
1. 每个子模型只训练一次；
2. 分类：在验证集概率上于单纯形内最小化 log-loss（SLSQP，失败退回
   Dirichlet 随机搜索 → 逆 log-loss 启发式），加少量 L2 正则防极端权重；
3. 回归：逆验证 MSE 归一化；
4. 权重与评分记录进 weight_report_，随模型一起持久化。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.models.base import BaseModel
from src.utils.logger import get_logger

log = get_logger("models.ensemble")


def _aligned_proba(model: BaseModel, X: pd.DataFrame, n_classes: int = 3) -> np.ndarray:
    if hasattr(model, "predict_proba_aligned"):
        return model.predict_proba_aligned(X, expected_classes=tuple(range(n_classes)))
    p = np.asarray(model.predict_proba(X))
    if p.ndim == 1:
        p = np.vstack([1.0 - p, p]).T
    if p.shape[1] < n_classes:
        p = np.hstack([p, np.zeros((p.shape[0], n_classes - p.shape[1]))])
    return p[:, :n_classes]


def _log_loss_of(probas: np.ndarray, y: np.ndarray, labels=(0, 1, 2)) -> float:
    y = np.asarray(y).astype(int)
    idx = {c: i for i, c in enumerate(labels)}
    n = len(y)
    ll = 0.0
    for i in range(n):
        col = idx.get(int(y[i]))
        p = probas[i, col] if col is not None else 1e-7
        ll -= np.log(float(np.clip(p, 1e-7, 1.0)))
    return ll / max(n, 1)


def optimize_simplex_weights(
    val_probas: List[np.ndarray],
    y_val: np.ndarray,
    l2_reg: float = 1e-3,
) -> np.ndarray:
    """在概率加权平均下最小化验证 log-loss，w ∈ 单纯形。"""
    n_models = len(val_probas)
    if n_models == 1:
        return np.array([1.0])
    P = np.stack(val_probas, axis=0)  # (n_models, n_samples, n_classes)
    y = np.asarray(y_val).astype(int)

    def objective(w: np.ndarray) -> float:
        avg = np.tensordot(w, P, axes=1)
        avg = np.clip(avg, 1e-7, 1.0)
        avg = avg / avg.sum(axis=1, keepdims=True)
        ll = 0.0
        for cls in range(avg.shape[1]):
            mask = y == cls
            if mask.any():
                ll -= np.log(avg[mask, cls]).sum()
        ll /= max(len(y), 1)
        return float(ll + l2_reg * np.sum(w ** 2))

    best_w: Optional[np.ndarray] = None
    best_score = np.inf

    # 1) SLSQP（有约束）
    try:
        from scipy.optimize import minimize

        w0 = np.full(n_models, 1.0 / n_models)
        res = minimize(
            objective,
            w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"maxiter": 300, "ftol": 1e-8},
        )
        if res.success and np.all(np.asarray(res.x) >= -1e-6):
            w = np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
            if w.sum() > 0:
                best_w, best_score = w / w.sum(), objective(w / w.sum())
    except Exception as e:
        log.warning("SLSQP weight optimize failed: %s", e)

    # 2) Dirichlet 随机搜索兜底
    rng = np.random.RandomState(42)
    concat = P.reshape(n_models, -1)  # not used directly; kept for clarity
    del concat
    for _ in range(600):
        w = rng.dirichlet(np.ones(n_models))
        s = objective(w)
        if s < best_score:
            best_w, best_score = w, s

    # 3) 逆 log-loss 启发式再兜底
    if best_w is None:
        inv = []
        for p in val_probas:
            ll = _log_loss_of(np.clip(p, 1e-7, 1.0), y)
            inv.append(1.0 / max(ll, 1e-3))
        inv = np.asarray(inv)
        best_w = inv / inv.sum()

    return best_w


class WeightedEnsemble(BaseModel):
    """多模型加权集成（分类概率加权 / 回归数值加权）。"""

    def __init__(
        self,
        models: List[BaseModel],
        task_type: str = "classification",
        use_purged_cv: bool = False,
        weights: Optional[List[float]] = None,
    ):
        super().__init__(name="WeightedEnsemble", task_type=task_type)
        if not models:
            raise ValueError("WeightedEnsemble 需要至少一个子模型")
        self.models = list(models)
        self.use_purged_cv = bool(use_purged_cv)  # 兼容旧调用
        n = len(self.models)
        if weights is not None and len(weights) == n:
            total = sum(weights) + 1e-12
            self.weights = [float(w) / total for w in weights]
        else:
            self.weights = [1.0 / n] * n
        self.is_calibrated = False
        self.weight_report_: Dict[str, Any] = {}

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ):
        n = len(self.models)
        for idx, model in enumerate(self.models):
            log.info("ensemble fit [%s/%s] %s", idx + 1, n, model.name)
            model.fit(X_train, y_train, X_val, y_val)  # 每个子模型仅训练一次

        if X_val is not None and y_val is not None and len(X_val) > 0:
            yv = y_val.values if hasattr(y_val, "values") else np.asarray(y_val)
            if self.task_type == "classification":
                val_probas = []
                val_scores = []
                for model in self.models:
                    try:
                        p = _aligned_proba(model, X_val, 3)
                        val_probas.append(p)
                        val_scores.append(_log_loss_of(np.clip(p, 1e-7, 1.0), yv))
                    except Exception as e:
                        log.warning("子模型 %s 验证集打分失败: %s", model.name, e)
                        val_probas.append(np.full((len(X_val), 3), 1.0 / 3.0))
                        val_scores.append(10.0)
                w = optimize_simplex_weights(val_probas, yv)
                self.weights = [round(float(x) / (w.sum() + 1e-12), 4) for x in w]
                self.weight_report_ = {
                    "method": "simplex_logloss",
                    "val_log_loss": [round(s, 5) for s in val_scores],
                    "ensemble_val_log_loss": round(
                        _log_loss_of(
                            self._weighted_average(val_probas, self.weights), yv
                        ),
                        5,
                    ),
                }
            else:
                inv = []
                for model in self.models:
                    try:
                        pred = np.asarray(model.predict(X_val)).reshape(-1)
                        mse = float(np.mean((pred - yv.reshape(-1)) ** 2)) + 1e-9
                        inv.append(1.0 / mse)
                    except Exception:
                        inv.append(1e-3)
                tot = sum(inv)
                self.weights = [round(float(x) / tot, 4) for x in inv]
                self.weight_report_ = {"method": "inverse_mse"}
            self.is_calibrated = True
            log.info(
                "ensemble weights %s %s",
                dict(zip([m.name for m in self.models], self.weights)),
                self.weight_report_,
            )
        else:
            self.weights = [round(1.0 / n, 4)] * n
            self.weight_report_ = {"method": "uniform_no_val"}

        feats: List[str] = []
        for m in self.models:
            feats.extend(getattr(m, "feature_names", []) or [])
        self.feature_names = sorted(set(feats))
        self.model = self
        return self

    # --------------------------------------------------------------- predict
    @staticmethod
    def _weighted_average(probas: List[np.ndarray], weights: List[float]) -> np.ndarray:
        out = np.zeros_like(probas[0], dtype=float)
        for p, w in zip(probas, weights):
            out = out + p * float(w)
        out = np.clip(out, 1e-7, 1.0)
        return out / out.sum(axis=1, keepdims=True)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type != "classification":
            raise AttributeError("回归集成请使用 predict")
        probas = [_aligned_proba(m, X, 3) for m in self.models]
        return self._weighted_average(probas, self.weights)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type == "classification":
            return np.argmax(self.predict_proba(X), axis=1)
        preds = [
            np.asarray(model.predict(X)).reshape(-1) * self.weights[idx]
            for idx, model in enumerate(self.models)
        ]
        return np.sum(preds, axis=0)

    # ------------------------------------------------------------ importance
    def get_feature_importance(self) -> pd.DataFrame:
        imp_dfs = []
        for idx, model in enumerate(self.models):
            df_imp = model.get_feature_importance()
            if df_imp is not None and not df_imp.empty:
                df_imp = df_imp.copy()
                df_imp["importance"] = df_imp["importance"] * self.weights[idx]
                imp_dfs.append(df_imp)
        if not imp_dfs:
            return pd.DataFrame(columns=["feature", "importance"])
        merged = pd.concat(imp_dfs, axis=0)
        grouped = merged.groupby("feature")["importance"].sum().reset_index()
        return grouped.sort_values("importance", ascending=False).reset_index(drop=True)


AdaptiveEnsemble = WeightedEnsemble
