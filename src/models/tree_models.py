"""树模型：LightGBM / XGBoost / CatBoost / RandomForest。"""
from __future__ import annotations

from typing import Any, Dict, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
import catboost as cb
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.features.auditor import FeatureAuditor
from src.models.base import BaseModel


class LightGBMModel(BaseModel):
    def __init__(self, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        default_params = {
            "n_estimators": 2000,
            "learning_rate": 0.02,
            "max_depth": 5,
            "num_leaves": 20,
            "min_child_samples": 80,
            "min_split_gain": 0.01,
            "subsample": 0.70,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": -1,
        }
        default_params.update(params or {})
        super().__init__(name="LightGBM", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self._validate_xy(X_train, y_train, X_val, y_val)
        raw_feats = self.extract_feature_names(X_train)
        self.feature_names, audit_report = self.auditor.audit_and_prune(X_train, raw_feats)
        if not self.feature_names:
            raise ValueError("特征审计后无可用特征")
        X_tr = X_train.loc[:, self.feature_names].replace([np.inf, -np.inf], np.nan)

        if self.task_type == "classification":
            self.model = lgb.LGBMClassifier(**self.params)
            eval_metric = "multi_logloss"
        else:
            self.model = lgb.LGBMRegressor(**self.params)
            eval_metric = "l2"

        fit_kwargs: Dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            X_v = X_val.loc[:, self.feature_names].replace([np.inf, -np.inf], np.nan)
            fit_kwargs["eval_set"] = [(X_v, y_val)]
            fit_kwargs["eval_metric"] = eval_metric
            fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=50, verbose=False)]

        self.model.fit(X_tr, y_train, **fit_kwargs)
        if self.task_type == "classification":
            self.classes_ = np.asarray(self.model.classes_)
        self.training_info_ = {
            "n_train": len(X_train),
            "n_val": 0 if X_val is None else len(X_val),
            "n_features": len(self.feature_names),
            "features": list(self.feature_names),
            "params": self.model.get_params(),
            "audit_report": audit_report,
            "best_iteration": getattr(self.model, "best_iteration_", None),
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(self._prepare_features(X))).reshape(-1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type != "classification":
            raise AttributeError("回归模型不支持 predict_proba，请使用 predict")
        return np.asarray(self.model.predict_proba(self._prepare_features(X)))


class XGBoostModel(BaseModel):
    def __init__(self, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        default_params = {
            "n_estimators": 2000,
            "learning_rate": 0.02,
            "max_depth": 4,
            "min_child_weight": 10.0,
            "subsample": 0.70,
            "colsample_bytree": 0.65,
            "gamma": 0.02,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0,
            "eval_metric": "mlogloss" if task_type == "classification" else "rmse",
        }
        default_params.update(params or {})
        super().__init__(name="XGBoost", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self._validate_xy(X_train, y_train, X_val, y_val)
        raw_feats = self.extract_feature_names(X_train)
        self.feature_names, audit_report = self.auditor.audit_and_prune(X_train, raw_feats)
        if not self.feature_names:
            raise ValueError("特征审计后无可用特征")
        X_tr = X_train.loc[:, self.feature_names].replace([np.inf, -np.inf], np.nan)

        self.model = xgb.XGBClassifier(**self.params) if self.task_type == "classification" else xgb.XGBRegressor(**self.params)
        fit_kwargs: Dict[str, Any] = {"verbose": False}
        if X_val is not None and y_val is not None:
            X_v = X_val.loc[:, self.feature_names].replace([np.inf, -np.inf], np.nan)
            fit_kwargs["eval_set"] = [(X_v, y_val)]
            try:
                self.model.set_params(early_stopping_rounds=50)
            except Exception as exc:
                raise RuntimeError("当前 XGBoost 无法设置 early_stopping_rounds") from exc
        try:
            self.model.fit(X_tr, y_train, **fit_kwargs)
        except TypeError as exc:
            raise RuntimeError("当前 XGBoost 不支持所用的 fit/early-stopping API") from exc

        if self.task_type == "classification":
            self.classes_ = np.asarray(self.model.classes_)
        self.training_info_ = {
            "n_train": len(X_train),
            "n_val": 0 if X_val is None else len(X_val),
            "n_features": len(self.feature_names),
            "features": list(self.feature_names),
            "params": self.model.get_params(),
            "audit_report": audit_report,
            "best_iteration": getattr(self.model, "best_iteration", None),
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(self._prepare_features(X))).reshape(-1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type != "classification":
            raise AttributeError("回归模型不支持 predict_proba，请使用 predict")
        return np.asarray(self.model.predict_proba(self._prepare_features(X)))


class CatBoostModel(BaseModel):
    def __init__(self, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        default_params = {
            "iterations": 2000,
            "learning_rate": 0.02,
            "depth": 5,
            "l2_leaf_reg": 6.0,
            "random_strength": 1.0,
            "bagging_temperature": 1.0,
            "random_seed": 42,
            "verbose": False,
            "allow_writing_files": False,
        }
        default_params.update(params or {})
        default_params.pop("early_stopping_rounds", None)
        super().__init__(name="CatBoost", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self._validate_xy(X_train, y_train, X_val, y_val)
        raw_feats = self.extract_feature_names(X_train)
        self.feature_names, audit_report = self.auditor.audit_and_prune(X_train, raw_feats)
        if not self.feature_names:
            raise ValueError("特征审计后无可用特征")
        X_tr = X_train.loc[:, self.feature_names].replace([np.inf, -np.inf], np.nan)

        self.model = cb.CatBoostClassifier(**self.params) if self.task_type == "classification" else cb.CatBoostRegressor(**self.params)
        fit_kwargs: Dict[str, Any] = {"verbose": False}
        if X_val is not None and y_val is not None:
            X_v = X_val.loc[:, self.feature_names].replace([np.inf, -np.inf], np.nan)
            fit_kwargs["eval_set"] = (X_v, y_val)
            fit_kwargs["early_stopping_rounds"] = 50
            fit_kwargs["use_best_model"] = True

        self.model.fit(X_tr, y_train, **fit_kwargs)
        if self.task_type == "classification":
            self.classes_ = np.asarray(self.model.classes_)
        self.training_info_ = {
            "n_train": len(X_train),
            "n_val": 0 if X_val is None else len(X_val),
            "n_features": len(self.feature_names),
            "features": list(self.feature_names),
            "params": dict(self.params),
            "audit_report": audit_report,
            "best_iteration": getattr(self.model, "best_iteration_", None),
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(self._prepare_features(X))).reshape(-1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type != "classification":
            raise AttributeError("回归模型不支持 predict_proba，请使用 predict")
        return np.asarray(self.model.predict_proba(self._prepare_features(X)))


class RandomForestModel(BaseModel):
    def __init__(self, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        default_params = {
            "n_estimators": 400,
            "max_depth": 7,
            "min_samples_split": 40,
            "min_samples_leaf": 20,
            "max_features": 0.5,
            "bootstrap": True,
            "max_samples": 0.7,
            "random_state": 42,
            "n_jobs": -1,
        }
        default_params.update(params or {})
        super().__init__(name="RandomForest", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self._validate_xy(X_train, y_train, X_val, y_val)
        raw_feats = self.extract_feature_names(X_train)
        self.feature_names, audit_report = self.auditor.audit_and_prune(X_train, raw_feats)
        if not self.feature_names:
            raise ValueError("特征审计后无可用特征")
        X_tr = X_train.loc[:, self.feature_names].replace([np.inf, -np.inf], np.nan)

        self.model = RandomForestClassifier(**self.params) if self.task_type == "classification" else RandomForestRegressor(**self.params)
        self.model.fit(X_tr, y_train)
        if self.task_type == "classification":
            self.classes_ = np.asarray(self.model.classes_)
        self.training_info_ = {
            "n_train": len(X_train),
            "n_val": 0 if X_val is None else len(X_val),
            "n_features": len(self.feature_names),
            "features": list(self.feature_names),
            "params": self.model.get_params(),
            "audit_report": audit_report,
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(self._prepare_features(X))).reshape(-1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type != "classification":
            raise AttributeError("回归模型不支持 predict_proba，请使用 predict")
        return np.asarray(self.model.predict_proba(self._prepare_features(X)))
