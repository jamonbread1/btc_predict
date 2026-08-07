import abc
import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, Union, List


class BaseModel(abc.ABC):
    """
    统一模型基类 (Base Model Interface)
    定义 fit, predict, predict_proba, save, load, feature_importance 标准规范。
    """

    def __init__(self, name: str, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        self.name = name
        self.task_type = task_type
        self.params = params or {}
        self.model = None
        self.feature_names: List[str] = []

    def extract_feature_names(self, X: pd.DataFrame) -> List[str]:
        """
        过滤除数据时间列、基本OHLCV列、标签列以外全部真正的有效数值型特征列
        """
        exclude_cols = {
            "timestamp", "open", "high", "low", "close", "volume",
            "target", "target_return", "target_log_return"
        }
        return [c for c in X.columns if c not in exclude_cols and np.issubdtype(X[c].dtype, np.number)]

    @abc.abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ):
        """训练模型接口"""
        pass

    @abc.abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """模型绝对结果预测 (分类类别 或 回归连续值)"""
        pass

    @abc.abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """分类模型概率预测矩阵 (n_samples, n_classes)"""
        pass

    def get_feature_importance(self) -> pd.DataFrame:
        """
        统一特征重要性排序输出
        """
        if not self.feature_names or self.model is None:
            return pd.DataFrame()
        
        try:
            if hasattr(self.model, "feature_importances_"):
                imp = self.model.feature_importances_
            elif hasattr(self.model, "get_feature_importance"):
                imp = self.model.get_feature_importance()
            else:
                return pd.DataFrame()

            df_imp = pd.DataFrame({
                "feature": self.feature_names,
                "importance": imp
            }).sort_values("importance", ascending=False).reset_index(drop=True)
            return df_imp
        except Exception:
            return pd.DataFrame()

    def save(self, file_path: Union[str, Path]):
        """
        保存整个对象序列化到硬盘
        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        print(f"💾 [Model] 已成功保存模型 [{self.name}] 至: {path}")

    @staticmethod
    def load(file_path: Union[str, Path]) -> "BaseModel":
        """
        从文件路径恢复模型实例
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"未找到保存的模型文件: {path}")
        model_obj = joblib.load(path)
        print(f"📂 [Model] 已成功加载模型 [{model_obj.name}] 来自: {path}")
        return model_obj
