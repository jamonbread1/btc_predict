"""
子模型超参数调优 (Optuna)
对 LightGBM / XGBoost / CatBoost 在时间切分验证集上最小化 log_loss。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, accuracy_score

from src.utils.logger import get_logger

log = get_logger("models.tuner")

try:
    import optuna
    from optuna.samplers import TPESampler

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


def _safe_log_loss(y_true, proba, labels=(0, 1, 2)) -> float:
    n_classes = len(labels)
    if proba.shape[1] < n_classes:
        pad = np.zeros((proba.shape[0], n_classes - proba.shape[1]))
        proba = np.hstack([proba, pad])
    proba = np.clip(proba[:, :n_classes], 1e-7, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    return float(log_loss(y_true, proba, labels=list(labels)))


class HyperparameterTuner:
    """为树模型搜索超参，返回 best_params 字典。"""

    def __init__(self, n_trials: int = 15, random_state: int = 42, timeout: Optional[int] = None):
        self.n_trials = max(1, int(n_trials))
        self.random_state = random_state
        self.timeout = timeout

    def tune(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        name = model_name.lower()
        if not HAS_OPTUNA:
            log.warning("optuna not installed — using default params for %s", name)
            return {}

        feats = feature_names or [
            c
            for c in X_train.columns
            if c not in {"timestamp", "open", "high", "low", "close", "volume", "target", "target_return", "target_log_return"}
            and np.issubdtype(X_train[c].dtype, np.number)
        ]
        X_tr = X_train[feats]
        X_v = X_val[feats]
        y_tr = y_train.astype(int)
        y_v = y_val.astype(int)

        if name in ("lightgbm", "lgbm"):
            objective = self._lgbm_objective(X_tr, y_tr, X_v, y_v)
        elif name in ("xgboost", "xgb"):
            objective = self._xgb_objective(X_tr, y_tr, X_v, y_v)
        elif name in ("catboost", "cat"):
            objective = self._cat_objective(X_tr, y_tr, X_v, y_v)
        else:
            log.warning("no tuner for model %s", name)
            return {}

        study = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(seed=self.random_state),
        )
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout, show_progress_bar=False)
        best = dict(study.best_params)
        log.info(
            "tuned %s | best_logloss=%.4f | trials=%s | params=%s",
            name,
            study.best_value,
            len(study.trials),
            best,
        )
        return best

    def tune_ensemble_members(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        members: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        members = members or ["lightgbm", "xgboost", "catboost"]
        out: Dict[str, Dict[str, Any]] = {}
        for m in members:
            out[m] = self.tune(m, X_train, y_train, X_val, y_val)
        return out

    def _lgbm_objective(self, X_tr, y_tr, X_v, y_v):
        import lightgbm as lgb

        def obj(trial: "optuna.Trial") -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 500),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "num_leaves": trial.suggest_int("num_leaves", 8, 48),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 120),
                "subsample": trial.suggest_float("subsample", 0.55, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbose": -1,
            }
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_v, y_v)],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            proba = model.predict_proba(X_v)
            return _safe_log_loss(y_v, proba)

        return obj

    def _xgb_objective(self, X_tr, y_tr, X_v, y_v):
        import xgboost as xgb

        def obj(trial: "optuna.Trial") -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 450),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 12.0),
                "subsample": trial.suggest_float("subsample", 0.55, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbosity": 0,
            }
            model = xgb.XGBClassifier(**params)
            try:
                model.set_params(early_stopping_rounds=30)
            except Exception:
                pass
            model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], verbose=False)
            proba = model.predict_proba(X_v)
            return _safe_log_loss(y_v, proba)

        return obj

    def _cat_objective(self, X_tr, y_tr, X_v, y_v):
        import catboost as cb

        def obj(trial: "optuna.Trial") -> float:
            params = {
                "iterations": trial.suggest_int("iterations", 150, 450),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
                "depth": trial.suggest_int("depth", 3, 7),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 12.0),
                "random_seed": self.random_state,
                "verbose": 0,
                "early_stopping_rounds": 30,
            }
            model = cb.CatBoostClassifier(**params)
            model.fit(X_tr, y_tr, eval_set=(X_v, y_v), verbose=False)
            proba = model.predict_proba(X_v)
            return _safe_log_loss(y_v, proba)

        return obj
