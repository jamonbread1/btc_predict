"""
子模型超参数调优 (Optuna)
- 时间切分验证集
- 目标：log_loss 为主，叠加方向命中与防塌缩惩罚
- 搜索空间偏正则化，降低过拟合
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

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
    if proba.ndim != 2:
        return 10.0
    if proba.shape[1] < n_classes:
        pad = np.zeros((proba.shape[0], n_classes - proba.shape[1]))
        proba = np.hstack([proba, pad])
    proba = np.clip(proba[:, :n_classes], 1e-7, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    return float(log_loss(y_true, proba, labels=list(labels)))


def _composite_score(y_true, proba) -> float:
    """越小越好：log_loss - λ * dir_acc + 单边预测惩罚。"""
    ll = _safe_log_loss(y_true, proba)
    pred = np.argmax(proba, axis=1)
    y = np.asarray(y_true).astype(int)
    mask = (y != 1) | (pred != 1)
    if mask.sum() > 0:
        dir_acc = float((pred[mask] == y[mask]).mean())
    else:
        dir_acc = 0.0
    vc = np.bincount(pred, minlength=3).astype(float)
    vc = vc / (vc.sum() + 1e-9)
    entropy = -np.sum(vc * np.log(vc + 1e-9))
    collapse_pen = max(0.0, 0.8 - entropy) * 0.5
    return ll - 0.20 * dir_acc + collapse_pen


class HyperparameterTuner:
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
            if c
            not in {
                "timestamp", "open", "high", "low", "close", "volume",
                "target", "target_return", "target_log_return", "funding_rate_raw",
            }
            and np.issubdtype(X_train[c].dtype, np.number)
        ]
        X_tr = X_train[feats]
        X_v = X_val[feats]
        y_tr = y_train.astype(int)
        y_v = y_val.astype(int)

        if len(X_v) < 50 or len(X_tr) < 100:
            log.warning("sample too small for optuna (%s/%s)", len(X_tr), len(X_v))
            return {}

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
            sampler=TPESampler(seed=self.random_state, multivariate=True),
        )
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout, show_progress_bar=False)
        best = dict(study.best_params)
        log.info("%s best composite=%.5f params=%s", name, study.best_value, best)
        return best

    def tune_ensemble_members(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Dict[str, Dict[str, Any]]:
        out = {}
        for m in ("lightgbm", "xgboost", "catboost"):
            out[m] = self.tune(m, X_train, y_train, X_val, y_val)
        return out

    def _lgbm_objective(self, X_tr, y_tr, X_v, y_v):
        import lightgbm as lgb

        def obj(trial: "optuna.Trial") -> float:
            params = {
                "objective": "multiclass",
                "num_class": 3,
                "n_estimators": trial.suggest_int("n_estimators", 120, 400),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 16, 48),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "min_child_samples": trial.suggest_int("min_child_samples", 40, 120),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 12.0, log=True),
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbose": -1,
            }
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_v, y_v)],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            return _composite_score(y_v, model.predict_proba(X_v))

        return obj

    def _xgb_objective(self, X_tr, y_tr, X_v, y_v):
        import xgboost as xgb

        def obj(trial: "optuna.Trial") -> float:
            params = {
                "objective": "multi:softprob",
                "num_class": 3,
                "n_estimators": trial.suggest_int("n_estimators", 120, 400),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "min_child_weight": trial.suggest_int("min_child_weight", 5, 30),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 12.0, log=True),
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbosity": 0,
            }
            model = xgb.XGBClassifier(**params)
            try:
                model.set_params(early_stopping_rounds=40)
            except Exception:
                pass
            model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], verbose=False)
            return _composite_score(y_v, model.predict_proba(X_v))

        return obj

    def _cat_objective(self, X_tr, y_tr, X_v, y_v):
        import catboost as cb

        def obj(trial: "optuna.Trial") -> float:
            params = {
                "iterations": trial.suggest_int("iterations", 120, 400),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
                "depth": trial.suggest_int("depth", 3, 7),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 16.0),
                "random_seed": self.random_state,
                "verbose": 0,
                "early_stopping_rounds": 40,
                "loss_function": "MultiClass",
            }
            model = cb.CatBoostClassifier(**params)
            model.fit(X_tr, y_tr, eval_set=(X_v, y_v), verbose=False)
            return _composite_score(y_v, model.predict_proba(X_v))

        return obj
