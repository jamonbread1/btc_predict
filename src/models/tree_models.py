import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
import warnings

import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from src.models.base import BaseModel
from src.features.auditor import FeatureAuditor

warnings.filterwarnings("ignore")


class LightGBMModel(BaseModel):
    """
    LightGBM 梯度提升决策树模型 (经防过拟合审计增强版)
    限制最大深度为 5、强制子节点最小样本数为 50、增强 L1/L2 正则与行列抽样比例。
    """

    def __init__(self, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        default_params = {
            "n_estimators": 400,
            "learning_rate": 0.03,
            "max_depth": 5,              # 严格限制最大深度，阻止多重分枝记忆噪声
            "num_leaves": 24,            # < 2^5 限制非完全树拟合
            "min_child_samples": 50,     # 叶子必须拥有充足的历史成交证据方可细分
            "subsample": 0.70,           # 每次选择 70% 行样本
            "colsample_bytree": 0.65,    # 仅使用 65% 的量化指标特征列
            "reg_alpha": 0.5,            # L1 稀疏性正则惩罚
            "reg_lambda": 3.0,           # L2 范数抑制极大权重值
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        if params:
            default_params.update(params)
        super().__init__(name="LightGBM", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None):
        raw_feats = self.extract_feature_names(X_train)
        # 经过特征审计与共线性排查
        self.feature_names, _ = self.auditor.audit_and_prune(X_train, raw_feats)
        X_tr = X_train[self.feature_names]

        if self.task_type == "classification":
            self.model = lgb.LGBMClassifier(**self.params)
        else:
            self.model = lgb.LGBMRegressor(**self.params)

        fit_kwargs = {}
        if X_val is not None and y_val is not None:
            X_v = X_val[self.feature_names]
            fit_kwargs["eval_set"] = [(X_v, y_val)]
            fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=35, verbose=False)]

        self.model.fit(X_tr, y_train, **fit_kwargs)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.feature_names])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type == "classification":
            return self.model.predict_proba(X[self.feature_names])
        preds = self.predict(X)
        return np.vstack([1.0 - preds, preds]).T


class XGBoostModel(BaseModel):
    """
    XGBoost 极端梯度提升树模型 (经防过拟合强化)
    """

    def __init__(self, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        default_params = {
            "n_estimators": 350,
            "learning_rate": 0.03,
            "max_depth": 5,              # 浅层限制
            "min_child_weight": 5.0,
            "subsample": 0.70,
            "colsample_bytree": 0.65,
            "reg_alpha": 0.5,
            "reg_lambda": 3.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0,
        }
        if params:
            default_params.update(params)
        super().__init__(name="XGBoost", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None):
        raw_feats = self.extract_feature_names(X_train)
        self.feature_names, _ = self.auditor.audit_and_prune(X_train, raw_feats)
        X_tr = X_train[self.feature_names]

        if self.task_type == "classification":
            self.model = xgb.XGBClassifier(**self.params)
        else:
            self.model = xgb.XGBRegressor(**self.params)

        fit_kwargs = {"verbose": False}
        if X_val is not None and y_val is not None:
            X_v = X_val[self.feature_names]
            fit_kwargs["eval_set"] = [(X_v, y_val)]
            try:
                self.model.set_params(early_stopping_rounds=30)
            except Exception:
                pass

        self.model.fit(X_tr, y_train, **fit_kwargs)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.feature_names])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type == "classification":
            return self.model.predict_proba(X[self.feature_names])
        preds = self.predict(X)
        return np.vstack([1.0 - preds, preds]).T


class CatBoostModel(BaseModel):
    """
    CatBoost 梯度提升算法 (内置树深为 5)
    """

    def __init__(self, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        default_params = {
            "iterations": 350,
            "learning_rate": 0.04,
            "depth": 5,
            "l2_leaf_reg": 4.0,
            "random_seed": 42,
            "verbose": 0,
            "early_stopping_rounds": 30,
        }
        if params:
            default_params.update(params)
        super().__init__(name="CatBoost", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None):
        raw_feats = self.extract_feature_names(X_train)
        self.feature_names, _ = self.auditor.audit_and_prune(X_train, raw_feats)
        X_tr = X_train[self.feature_names]

        if self.task_type == "classification":
            self.model = cb.CatBoostClassifier(**self.params)
        else:
            self.model = cb.CatBoostRegressor(**self.params)

        eval_set = (X_val[self.feature_names], y_val) if X_val is not None and y_val is not None else None
        self.model.fit(X_tr, y_train, eval_set=eval_set, verbose=False)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.feature_names]).squeeze()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type == "classification":
            return self.model.predict_proba(X[self.feature_names])
        preds = self.predict(X)
        return np.vstack([1.0 - preds, preds]).T


class RandomForestModel(BaseModel):
    """
    随机森林 (Random Forest) - 控制深度及内部叶数
    """

    def __init__(self, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        default_params = {
            "n_estimators": 120,
            "max_depth": 7,
            "min_samples_split": 20,
            "min_samples_leaf": 10,
            "random_state": 42,
            "n_jobs": -1,
        }
        if params:
            default_params.update(params)
        super().__init__(name="RandomForest", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series, X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None):
        raw_feats = self.extract_feature_names(X_train)
        self.feature_names, _ = self.auditor.audit_and_prune(X_train, raw_feats)
        X_tr = X_train[self.feature_names]

        if self.task_type == "classification":
            self.model = RandomForestClassifier(**self.params)
        else:
            self.model = RandomForestRegressor(**self.params)
        self.model.fit(X_tr, y_train)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.feature_names])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type == "classification":
            return self.model.predict_proba(X[self.feature_names])
        preds = self.predict(X)
        return np.vstack([1.0 - preds, preds]).T
