"""自适应 / 加权集成（WeightedEnsemble 为对外正式名，AdaptiveEnsemble 为别名）。"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.models.base import BaseModel


class WeightedEnsemble(BaseModel):
    """
    多模型加权集成。
    use_purged_cv: 保留参数以兼容旧调用；当前权重仍用 val 准确率粗校准
    （完整 purged CV 在 pipeline/cv 中处理）。
    """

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
        self.use_purged_cv = bool(use_purged_cv)
        n = len(self.models)
        if weights is not None and len(weights) == n:
            total = sum(weights) + 1e-12
            self.weights = [float(w) / total for w in weights]
        else:
            self.weights = [1.0 / n] * n
        self.is_calibrated = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ):
        if X_val is not None and y_val is not None and self.task_type == "classification":
            raw_weights = []
            for model in self.models:
                try:
                    model.fit(X_train, y_train, X_val, y_val)
                    pred = model.predict(X_val)
                    yv = y_val.values if hasattr(y_val, "values") else np.asarray(y_val)
                    acc = float((np.asarray(pred).reshape(-1) == yv.reshape(-1)).mean())
                    raw_weights.append(max(acc, 1e-3))
                except Exception as e:
                    print(f"⚠️ 子模型 {getattr(model, 'name', model)} 校准失败: {e}")
                    raw_weights.append(1e-3)
            total_w = sum(raw_weights) + 1e-9
            self.weights = [round(w / total_w, 4) for w in raw_weights]
            self.is_calibrated = True
            print(
                f"🎯 [WeightedEnsemble] 权值校准: "
                f"{dict(zip([m.name for m in self.models], self.weights))}"
            )
        else:
            n = len(self.models)
            self.weights = [round(1.0 / n, 4)] * n

        for idx, model in enumerate(self.models):
            print(f"🔧 [WeightedEnsemble] 训练 [{idx+1}/{len(self.models)}]: {model.name}")
            model.fit(X_train, y_train, X_val, y_val)

        feats: List[str] = []
        for m in self.models:
            feats.extend(getattr(m, "feature_names", []) or [])
        self.feature_names = sorted(set(feats))
        self.model = self
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type != "classification":
            raise AttributeError("回归集成请使用 predict")
        probas = []
        for idx, model in enumerate(self.models):
            if hasattr(model, "predict_proba_aligned"):
                p = model.predict_proba_aligned(X, expected_classes=(0, 1, 2))
            else:
                p = np.asarray(model.predict_proba(X))
                if p.ndim == 1:
                    p = np.vstack([1.0 - p, p]).T
                if p.shape[1] < 3:
                    pad = np.zeros((p.shape[0], 3 - p.shape[1]))
                    p = np.hstack([p, pad])
                p = p[:, :3]
            probas.append(p * self.weights[idx])
        sum_proba = np.sum(probas, axis=0)
        s = sum_proba.sum(axis=1, keepdims=True)
        s = np.where(s <= 0, 1.0, s)
        return sum_proba / s

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type == "classification":
            return np.argmax(self.predict_proba(X), axis=1)
        preds = [
            np.asarray(model.predict(X)).reshape(-1) * self.weights[idx]
            for idx, model in enumerate(self.models)
        ]
        return np.sum(preds, axis=0)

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
