"""统一模型基类。"""
from __future__ import annotations

import abc
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

logger = logging.getLogger(__name__)


class BaseModel(abc.ABC):
    EXCLUDED_COLUMNS = {
        "timestamp", "open", "high", "low", "close", "volume",
        "target", "target_return", "target_log_return", "funding_rate_raw",
    }
    SUPPORTED_TASK_TYPES = {"classification", "regression"}

    def __init__(self, name: str, task_type: str = "classification", params: Optional[Dict[str, Any]] = None) -> None:
        if task_type not in self.SUPPORTED_TASK_TYPES:
            raise ValueError(f"不支持的 task_type: {task_type!r}")
        self.name = name
        self.task_type = task_type
        self.params = dict(params or {})
        self.model: Optional[Any] = None
        self.feature_names: List[str] = []
        self.classes_: Optional[np.ndarray] = None
        self.training_info_: Dict[str, Any] = {}

    def extract_feature_names(self, X: pd.DataFrame) -> List[str]:
        self._validate_dataframe(X)
        names: List[str] = []
        for column in X.columns:
            if column in self.EXCLUDED_COLUMNS:
                continue
            try:
                if is_numeric_dtype(X[column]) and not is_bool_dtype(X[column]):
                    names.append(column)
            except Exception:
                continue
        return names

    def _prepare_features(self, X: pd.DataFrame, *, training: bool = False) -> pd.DataFrame:
        self._validate_dataframe(X)
        if training:
            feature_names = self.extract_feature_names(X)
            if not feature_names:
                raise ValueError("未找到可用于训练的数值型特征列")
            self.feature_names = feature_names
        else:
            self._check_fitted()
            if not self.feature_names:
                raise RuntimeError("模型没有记录训练特征")
            missing = [c for c in self.feature_names if c not in X.columns]
            if missing:
                raise ValueError(f"预测数据缺少训练特征列: {missing[:20]}")
        return X.loc[:, self.feature_names].replace([np.inf, -np.inf], np.nan).copy()

    @staticmethod
    def _validate_dataframe(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"X 必须是 pandas.DataFrame，实际为 {type(X).__name__}")
        if X.empty:
            raise ValueError("输入 DataFrame 不能为空")
        if X.columns.has_duplicates:
            raise ValueError(f"重复列名: {X.columns[X.columns.duplicated()].tolist()}")

    def _check_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("模型尚未训练或加载")

    def _validate_xy(self, X, y, X_val=None, y_val=None) -> None:
        if len(X) != len(y):
            raise ValueError(f"X/y 样本数不一致: {len(X)} vs {len(y)}")
        if y.isna().any():
            raise ValueError("训练标签存在 NaN")
        if self.task_type == "classification" and y.nunique(dropna=True) < 2:
            raise ValueError(f"分类训练集至少需要两个类别: {y.unique().tolist()}")
        if (X_val is None) != (y_val is None):
            raise ValueError("X_val 与 y_val 必须同时提供或同时为 None")

    @abc.abstractmethod
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        raise NotImplementedError

    @abc.abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError(f"模型 {self.name!r} 不支持 predict_proba")

    def predict_proba_aligned(self, X: pd.DataFrame, expected_classes=(0, 1, 2)) -> np.ndarray:
        if self.task_type != "classification":
            raise AttributeError("回归模型不支持 predict_proba_aligned")
        raw = self.predict_proba(X)
        out = np.zeros((len(X), len(expected_classes)), dtype=float)
        if self.classes_ is None:
            n = min(raw.shape[1], len(expected_classes))
            out[:, :n] = raw[:, :n]
            return out
        class_to_col = {cls: i for i, cls in enumerate(self.classes_)}
        for j, cls in enumerate(expected_classes):
            src = class_to_col.get(cls)
            if src is not None and src < raw.shape[1]:
                out[:, j] = raw[:, src]
        return out

    def set_feature_scaler(self, scaler: Any, feature_names: List[str]) -> "BaseModel":
        """把训练时拟合的缩放器绑进模型对象（pickle 随模型一起保存）。

        修复点：训练走 split_and_scale（RobustScaler），此前实盘推理直接用原始尺度
        特征喂给在缩放空间里学出的树模型，分裂阈值全部错位。缩放器随模型保存，
        保证训练/推理永远用同一份（数据、缩放器、模型）配套。"""
        self._feature_scaler = scaler
        self._feature_scaler_cols = list(feature_names or [])
        return self

    def scale_input_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """推理前应用绑定的缩放器；未绑定（旧模型）时原样返回，行为兼容。"""
        scaler = getattr(self, "_feature_scaler", None)
        if scaler is None:
            return X
        cols = [c for c in getattr(self, "_feature_scaler_cols", []) if c in X.columns]
        if not cols:
            return X
        X = X.copy()
        # 先把要变换的列转成 float：int 列直接赋 float 结果会触发 LossySetitemError
        for c in cols:
            if not pd.api.types.is_float_dtype(X[c]):
                X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
        X.loc[:, cols] = scaler.transform(X[cols])
        return X

    def get_feature_importance(self) -> pd.DataFrame:
        self._check_fitted()
        if not self.feature_names:
            return pd.DataFrame(columns=["feature", "importance"])
        if hasattr(self.model, "feature_importances_"):
            importance = self.model.feature_importances_
        elif hasattr(self.model, "get_feature_importance"):
            importance = self.model.get_feature_importance()
        elif hasattr(self.model, "coef_"):
            coefficients = np.asarray(self.model.coef_)
            importance = np.abs(coefficients) if coefficients.ndim == 1 else np.mean(np.abs(coefficients), axis=0)
        else:
            return pd.DataFrame(columns=["feature", "importance"])
        importance = np.asarray(importance).reshape(-1)
        if len(importance) != len(self.feature_names):
            logger.warning("特征重要性长度不一致: %s vs %s", len(importance), len(self.feature_names))
            return pd.DataFrame(columns=["feature", "importance"])
        return (
            pd.DataFrame({"feature": self.feature_names, "importance": importance})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self, file_path: Union[str, Path]) -> Path:
        """原子保存：先写临时文件再 os.replace，杜绝并发读到半个 pickle。"""
        import os
        self._check_fitted()
        path = Path(file_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.name + ".tmp")
        joblib.dump(self, tmp_path)
        os.replace(tmp_path, path)
        logger.info("模型 %s 已原子保存至 %s", self.name, path)
        return path

    @classmethod
    def load(cls, file_path: Union[str, Path]) -> "BaseModel":
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"未找到模型文件: {path}")
        model_obj = joblib.load(path)
        if not isinstance(model_obj, BaseModel):
            raise TypeError(f"不是 BaseModel 实例: {type(model_obj).__name__}")
        return model_obj
