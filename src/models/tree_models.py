"""树模型：LightGBM / XGBoost / CatBoost / RandomForest。"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
import catboost as cb
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.features.auditor import FeatureAuditor
from src.models.base import BaseModel

class _TreeModel(BaseModel):
    """只在训练集审计/插补；每次 fit 独立解析参数，避免重训继承上次的限制。"""

    def fit(self, X_train, y_train, X_val=None, y_val=None, sample_weight=None):
        self._validate_xy(X_train, y_train, X_val, y_val)
        if X_val is not None:
            self._validate_dataframe(X_val)
            if len(X_val) != len(y_val) or y_val.isna().any():
                raise ValueError("验证标签缺失或长度不符")
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=float)
            if (sample_weight.shape != (len(X_train),) or not np.isfinite(sample_weight).all()
                    or (sample_weight < 0).any() or not sample_weight.any()):
                raise ValueError("sample_weight 必须逐行对应、有限、非负且不能全为零")

        names, report = self.auditor.audit_and_prune(X_train, self.extract_feature_names(X_train))
        if not names:
            raise ValueError("特征审计后无可用特征")
        train = X_train.loc[:, names].replace([np.inf, -np.inf], np.nan)
        params = self.params.copy()
        limit = max(1, int(os.getenv('BTC_TREE_THREADS', min(4, (os.cpu_count() or 2) - 1))))
        jobs = params.pop('n_jobs', None)
        if self.name == 'CatBoost':
            jobs = params.pop('thread_count', jobs)
        elif self.name == 'LightGBM':
            jobs = params.pop('num_threads', jobs)
        key = 'thread_count' if self.name == 'CatBoost' else 'n_jobs'
        params[key] = min(limit, jobs) if jobs and jobs > 0 else limit
        kwargs = {'sample_weight': sample_weight}
        rounds = params.pop('early_stopping_rounds', 50)
        imputer = None
        if self.name == 'RandomForest':
            imputer = SimpleImputer(strategy='median', keep_empty_features=True).set_output(transform='pandas')
            train = imputer.fit_transform(train)
        elif X_val is not None:
            val = X_val.loc[:, names].replace([np.inf, -np.inf], np.nan)
            kwargs['eval_set'] = [(val, y_val)]
        else:
            count = 'iterations' if self.name == 'CatBoost' else 'n_estimators'
            params[count] = min(300, params[count])

        classification = self.task_type == 'classification'
        classes = y_train.nunique() if classification else 0
        model = self._build(params, kwargs, classes, rounds, len(train))
        model.fit(train, y_train, **kwargs)
        self.model, self.feature_names, self.imputer_ = model, names, imputer
        self.classes_ = np.asarray(model.classes_) if classification else None
        iteration, metric, score = self._validation_result() if 'eval_set' in kwargs else (None, None, None)
        self.training_info_ = {
            'n_train': len(train), 'n_val': 0 if X_val is None else len(X_val),
            'n_features': len(names), 'features': list(names), 'params': model.get_params(),
            'audit_report': report, 'best_iteration': iteration, 'val_metric': metric,
            'val_best_score': score, 'importance_type': params.get('importance_type', self.importance_type),
            'top_features': self.get_feature_importance().head(20).to_dict('records'),
        }
        return self

    def _prepare_features(self, X, *, training=False):
        frame = super()._prepare_features(X, training=training)
        imputer = getattr(self, 'imputer_', None)
        return imputer.transform(frame) if imputer is not None and not training else frame

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(self._prepare_features(X))).reshape(-1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task_type != 'classification':
            raise AttributeError('回归模型不支持 predict_proba，请使用 predict')
        return np.asarray(self.model.predict_proba(self._prepare_features(X)))


def _score_at(metrics, index, *, last=False):
    if not metrics or index is None or index < 0:
        return None, None
    metric = next(reversed(metrics)) if last else next(iter(metrics))
    return metric, float(metrics[metric][index])


class LightGBMModel(_TreeModel):
    def __init__(self, task_type: str = "classification", params: Optional[Dict[str, Any]] = None):
        default_params = {
            "n_estimators": 2000,
            "learning_rate": 0.02,
            "max_depth": 5,
            "num_leaves": 20,
            "min_split_gain": 0.01,
            "subsample": 0.70,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": 42,
            "verbosity": -1,
        }
        default_params.update(params or {})
        super().__init__(name="LightGBM", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    importance_type = 'gain'

    def _build(self, params, kwargs, classes, rounds, size):
        params.setdefault('min_child_samples', max(80, int(size * 0.003)))
        params.setdefault('importance_type', 'gain')
        metric = params.pop('eval_metric', None)
        if classes:
            params.setdefault('objective', 'binary' if classes == 2 else 'multiclass')
            default = 'binary_logloss' if classes == 2 else 'multi_logloss'
        else:
            default = params.get('objective', 'l2')
        params.setdefault('metric', metric or default)
        if 'eval_set' in kwargs and rounds:
            kwargs['callbacks'] = [lgb.early_stopping(rounds, first_metric_only=True, verbose=False)]
        return (lgb.LGBMClassifier if classes else lgb.LGBMRegressor)(**params)

    def _validation_result(self):
        best = self.model.best_iteration_
        metrics = next(iter(self.model.evals_result_.values()), {})
        return best, *_score_at(metrics, best - 1 if best else None)


class XGBoostModel(_TreeModel):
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
            "verbosity": 0,
        }
        default_params.update(params or {})
        super().__init__(name="XGBoost", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    importance_type = 'gain'

    def _build(self, params, kwargs, classes, rounds, size):
        params.setdefault('importance_type', 'gain')
        if classes:
            params.setdefault('objective', 'binary:logistic' if classes == 2 else 'multi:softprob')
            params.setdefault('eval_metric', 'logloss' if classes == 2 else 'mlogloss')
        else:
            robust = params.get('objective') == 'reg:pseudohubererror'
            params.setdefault('eval_metric', 'mphe' if robust else 'rmse')
        if 'eval_set' in kwargs and rounds:
            params['early_stopping_rounds'] = rounds
        kwargs['verbose'] = False
        return (xgb.XGBClassifier if classes else xgb.XGBRegressor)(**params)

    def _validation_result(self):
        best = getattr(self.model, 'best_iteration', None)
        return best, *_score_at(self.model.evals_result()['validation_0'], best, last=True)


class CatBoostModel(_TreeModel):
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
        super().__init__(name="CatBoost", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    importance_type = 'PredictionValuesChange'

    def _build(self, params, kwargs, classes, rounds, size):
        if 'eval_set' in kwargs:
            kwargs['eval_set'] = kwargs['eval_set'][0]
            params.setdefault('use_best_model', True)
            if rounds:
                params['early_stopping_rounds'] = rounds
        else:
            params.pop('use_best_model', None)
        return (cb.CatBoostClassifier if classes else cb.CatBoostRegressor)(**params)

    def _validation_result(self):
        best = self.model.best_iteration_
        metrics = self.model.get_evals_result().get('validation', {})
        return best, *_score_at(metrics, best)


class RandomForestModel(_TreeModel):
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
        }
        default_params.update(params or {})
        super().__init__(name="RandomForest", task_type=task_type, params=default_params)
        self.auditor = FeatureAuditor()

    importance_type = 'impurity'

    def _build(self, params, kwargs, classes, rounds, size):
        return (RandomForestClassifier if classes else RandomForestRegressor)(**params)
