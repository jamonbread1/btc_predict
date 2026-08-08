"""子模型超参数调优 (Optuna)。

相比旧版的优化：
1. 目标函数改为 Purged walk-forward CV 多折平均 OOS 分数（不再用单一切分，
   显著降低「挑到碰巧适配某个验证窗」的过拟合风险）
2. 分数 = 平均 log-loss + 0.5×折间 std（惩罚不稳定）+ 防塌缩惩罚 + 方向奖励
3. 首个 trial 固定为当前默认超参基线（enqueue_trial），保证不会越调越差太多
4. MedianPruner 提前剪掉了明显差的 trial，省时间
5. 调优结果由调用方统一 save_tuned_hyperparams（单一事实来源）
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
    from optuna.pruners import MedianPruner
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
    """越小越好：log_loss - λ·dir_acc + 防塌缩惩罚。"""
    ll = _safe_log_loss(y_true, proba)
    pred = np.argmax(proba, axis=1)
    y = np.asarray(y_true).astype(int)
    mask = (y != 1) | (pred != 1)
    dir_acc = float((pred[mask] == y[mask]).mean()) if mask.sum() > 0 else 0.0
    vc = np.bincount(pred, minlength=3).astype(float)
    vc = vc / (vc.sum() + 1e-9)
    entropy = -np.sum(vc * np.log(vc + 1e-9))
    collapse_pen = max(0.0, 0.8 - entropy) * 0.5
    return ll - 0.20 * dir_acc + collapse_pen


def _purged_folds(n: int, n_folds: int, embargo: int) -> List[tuple]:
    """扩张窗 walk-forward，train/test 之间留 embargo 禁运期。"""
    n_folds = max(2, int(n_folds))
    fold_size = n // (n_folds + 1)
    folds = []
    for k in range(n_folds):
        train_end = (k + 1) * fold_size
        test_start = train_end + max(0, int(embargo))
        test_end = min(test_start + fold_size, n)
        if test_start >= test_end or train_end < 50:
            continue
        folds.append((np.arange(0, train_end), np.arange(test_start, test_end)))
    return folds


# 搜索空间（定义集中，便于审计；偏正则化方向）
def _lgbm_space(trial) -> Dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 16, 48),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "min_child_samples": trial.suggest_int("min_child_samples", 40, 120),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 12.0, log=True),
    }


def _xgb_space(trial) -> Dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "min_child_weight": trial.suggest_int("min_child_weight", 5, 30),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 12.0, log=True),
    }


def _cat_space(trial) -> Dict[str, Any]:
    return {
        "iterations": trial.suggest_int("iterations", 150, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "depth": trial.suggest_int("depth", 3, 7),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 16.0),
    }


BASELINE_PARAMS: Dict[str, Dict[str, Any]] = {
    "lightgbm": {
        "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 24,
        "max_depth": 5, "min_child_samples": 80, "subsample": 0.7,
        "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 5.0,
    },
    "xgboost": {
        "n_estimators": 300, "learning_rate": 0.03, "max_depth": 4,
        "min_child_weight": 10, "subsample": 0.7, "colsample_bytree": 0.65,
        "reg_alpha": 1.0, "reg_lambda": 5.0,
    },
    "catboost": {
        "iterations": 300, "learning_rate": 0.03, "depth": 5, "l2_leaf_reg": 6.0,
    },
}


class HyperparameterTuner:
    def __init__(
        self,
        n_trials: int = 15,
        random_state: int = 42,
        timeout: Optional[int] = None,
        cv_folds: int = 3,
        embargo_bars: int = 24,
    ):
        self.n_trials = max(1, int(n_trials))
        self.random_state = random_state
        self.timeout = timeout
        self.cv_folds = max(2, int(cv_folds))
        self.embargo_bars = max(0, int(embargo_bars))
        self.best_scores_: Dict[str, float] = {}

    # ------------------------------------------------------------------ API
    def tune(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        name = _canonical_name(model_name)
        if not HAS_OPTUNA:
            log.warning("optuna not installed — using baseline params for %s", name)
            return dict(BASELINE_PARAMS.get(name, {}))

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
        # CV 在 train+val 合并后的时间连续段上进行（保持时间顺序）
        if X_val is not None and y_val is not None and len(X_val) >= 50:
            X_all = pd.concat([X_train[feats], X_val[feats]], axis=0).reset_index(drop=True)
            y_all = pd.concat([y_train, y_val], axis=0).reset_index(drop=True).astype(int)
        else:
            X_all = X_train[feats].reset_index(drop=True)
            y_all = y_train.reset_index(drop=True).astype(int)

        if len(X_all) < 300:
            log.warning("sample too small for CV tuning (%s) — baseline for %s", len(X_all), name)
            return dict(BASELINE_PARAMS.get(name, {}))

        folds = _purged_folds(len(X_all), self.cv_folds, self.embargo_bars)
        builder = _BUILDERS.get(name)
        if builder is None:
            log.warning("no tuner for model %s", name)
            return {}

        def objective(trial: "optuna.Trial") -> float:
            params = _SPACES[name](trial)
            fold_scores = []
            for i, (tr_idx, te_idx) in enumerate(folds):
                model = builder(params, self.random_state)
                model.fit(X_all.iloc[tr_idx], y_all.iloc[tr_idx])
                proba = predict_proba_any(model, X_all.iloc[te_idx])
                score = _composite_score(y_all.iloc[te_idx].values, proba)
                fold_scores.append(score)
                trial.report(float(np.mean(fold_scores)), i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            # 平均分 + 折间波动惩罚
            return float(np.mean(fold_scores) + 0.5 * np.std(fold_scores))

        study = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(seed=self.random_state, multivariate=True),
            pruner=MedianPruner(n_startup_trials=max(2, self.n_trials // 3), n_warmup_steps=0),
        )
        baseline = BASELINE_PARAMS.get(name)
        if baseline:
            study.enqueue_trial(baseline)  # 基线保底
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout, show_progress_bar=False)

        best = dict(study.best_params)
        self.best_scores_[name] = float(study.best_value)
        log.info("%s best cv composite=%.5f params=%s", name, study.best_value, best)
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


# ------------------------------------------------------------------ builders
def _canonical_name(name: str) -> str:
    n = str(name).lower()
    return {"lgbm": "lightgbm", "xgb": "xgboost", "cat": "catboost"}.get(n, n)


def _build_lgbm(params: Dict[str, Any], seed: int):
    import lightgbm as lgb

    return lgb.LGBMClassifier(
        objective="multiclass", num_class=3, random_state=seed,
        n_jobs=-1, verbose=-1, **params,
    )


def _build_xgb(params: Dict[str, Any], seed: int):
    import xgboost as xgb

    return xgb.XGBClassifier(
        objective="multi:softprob", num_class=3, random_state=seed,
        n_jobs=-1, verbosity=0, tree_method="hist", eval_metric="mlogloss", **params,
    )


def _build_cat(params: Dict[str, Any], seed: int):
    import catboost as cb

    return cb.CatBoostClassifier(
        loss_function="MultiClass", random_seed=seed, verbose=0,
        allow_writing_files=False, **params,
    )


_BUILDERS = {"lightgbm": _build_lgbm, "xgboost": _build_xgb, "catboost": _build_cat}
_SPACES = {"lightgbm": _lgbm_space, "xgboost": _xgb_space, "catboost": _cat_space}


def predict_proba_any(model, X: pd.DataFrame) -> np.ndarray:
    """统一取三列对齐概率。"""
    p = np.asarray(model.predict_proba(X))
    if p.ndim == 1:
        p = np.vstack([1.0 - p, p]).T
    if p.shape[1] < 3:
        p = np.hstack([p, np.zeros((p.shape[0], 3 - p.shape[1]))])
    p = p[:, :3]
    return p / np.clip(p.sum(axis=1, keepdims=True), 1e-9, None)
