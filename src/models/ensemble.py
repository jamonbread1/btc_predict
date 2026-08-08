"""自适应加权集成。"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.models.base import BaseModel


class AdaptiveEnsemble(BaseModel):
    def __init__(self, models: List[BaseModel], task_type: str = "classification"):
        super().__init__(name="AdaptiveEnsemble", task_type=task_type)
        self.models = models
        self.weights = [1.0 / max(len(models), 1)] * len(models)
        self.is_calibrated = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ):
        # 1. 可选：在 val 上粗校准权重（注意：会占用 val，OOS 需另留 holdout）
        if X_val is not None and y_val is not None and self.task_type == "classification":
            raw_weights = []
            for model in self.models:
                try:
                    model.fit(X_train, y_train, X_val, y_val)
                    pred = model.predict(X_val)
                    acc = float((pred == y_val.values).mean())
                    raw_weights.append(max(acc, 1e-3))
                except Exception as e:
                    print(f"⚠️ 子模型 {model.name} 校准失败: {e}")
                    raw_weights.append(1e-3)
            total_w = sum(raw_weights) + 1e-9
            self.weights = [round(w / total_w, 4) for w in raw_weights]
            self.is_calibrated = True
            print(
                f"🎯 [AdaptiveEnsemble] 权值校准: "
                f"{dict(zip([m.name for m in self.models], self.weights))}"
            )
        else:
            self.weights = [round(1.0 / len(self.models), 4)] * len(self.models)

        for idx, model in enumerate(self.models):
            print(f"🔧 [AdaptiveEnsemble] 训练 [{idx+1}/{len(self.models)}]: {model.name}")
            model.fit(X_train, y_train, X_val, y_val)

        # 聚合特征名（取并集仅用于展示；预测走各子模型自己的列）
        feats = []
        for m in self.models:
            feats.extend(getattr(m, "feature_names", []) or [])
        self.feature_names = sorted(set(feats))
        self.model = self  # 标记已 fit，满足 BaseModel.save 检查
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """加权平均概率；各子模型按 (0,1,2) 对齐后再合成。"""
        probas = []
        for idx, model in enumerate(self.models):
            if hasattr(model, "predict_proba_aligned"):
                p = model.predict_proba_aligned(X, expected_classes=(0, 1, 2))
            else:
                p = model.predict_proba(X)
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
            proba = self.predict_proba(X)
            return np.argmax(proba, axis=1)
        preds = [model.predict(X) * self.weights[idx] for idx, model in enumerate(self.models)]
        return np.sum(preds, axis=0)

    def get_feature_importance(self) -> pd.DataFrame:
        imp_dfs = []
        for idx, model in enumerate(self.models):
            df_imp = model.get_feature_importance()
            if not df_imp.empty:
                df_imp = df_imp.copy()
                df_imp["importance"] = df_imp["importance"] * self.weights[idx]
                imp_dfs.append(df_imp)
        if not imp_dfs:
            return pd.DataFrame()
        merged = pd.concat(imp_dfs, axis=0)
        grouped = merged.groupby("feature")["importance"].sum().reset_index()
        return grouped.sort_values("importance", ascending=False).reset_index(drop=True)
