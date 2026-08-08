"""单模型 LightGBM 分类器（默认路径，不做强制 ensemble）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

EXCLUDE = {
    "timestamp", "ts", "open", "high", "low", "close", "volume",
    "buy_vol", "sell_vol", "cvd", "target", "target_return",
}


class LightGBMClassifier:
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "max_depth": 5,
            "num_leaves": 24,
            "min_child_samples": 60,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": -1,
            "class_weight": "balanced",
        }
        if params:
            self.params.update(params)
        self.model: Optional[lgb.LGBMClassifier] = None
        self.feature_names: List[str] = []
        self.classes_: Optional[np.ndarray] = None

    def _feature_cols(self, X: pd.DataFrame) -> List[str]:
        cols = []
        for c in X.columns:
            if c in EXCLUDE:
                continue
            if pd.api.types.is_numeric_dtype(X[c]):
                cols.append(c)
        return cols

    def fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None) -> "LightGBMClassifier":
        self.feature_names = self._feature_cols(X)
        Xm = X[self.feature_names].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        self.model = lgb.LGBMClassifier(**self.params)
        fit_kw = {}
        if X_val is not None and y_val is not None:
            Xv = X_val[self.feature_names].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            fit_kw["eval_set"] = [(Xv, y_val)]
        self.model.fit(Xm, y, **fit_kw)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("模型未训练")
        Xm = X[self.feature_names].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return self.model.predict_proba(Xm)

    def predict_dir_proba(self, X: pd.DataFrame) -> Dict[str, float]:
        p = self.predict_proba(X)[-1]
        mapping = {"UP": 0.0, "DOWN": 0.0, "NEUTRAL": 0.0}
        for i, c in enumerate(self.classes_):
            if int(c) == 2:
                mapping["UP"] = float(p[i])
            elif int(c) == 0:
                mapping["DOWN"] = float(p[i])
            else:
                mapping["NEUTRAL"] = float(p[i])
        s = sum(mapping.values()) or 1.0
        return {k: v / s for k, v in mapping.items()}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "features": self.feature_names, "classes": self.classes_, "params": self.params}, path)

    @classmethod
    def load(cls, path: str | Path) -> "LightGBMClassifier":
        obj = joblib.load(path)
        m = cls(params=obj.get("params"))
        m.model = obj["model"]
        m.feature_names = obj["features"]
        m.classes_ = obj["classes"]
        return m
