"""Ensemble：Logistic + RF (+可选 LGBM)

- 仅接入 Walk-Forward 验证后的启用因子（stability / p_adj）
- 特征与 Miner 同构：compute_atom_matrix + rank12/delay1
- Purged+Embargo TimeSeriesSplit OOF 堆叠
- 可选 Optuna；末段 holdout 仅报告
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import RobustScaler

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover
    LGBMClassifier = None  # type: ignore

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except Exception:  # pragma: no cover
    HAS_OPTUNA = False

from factors.atoms import compute_atom_matrix
from models.cv import make_cv

logger = logging.getLogger("models.ensemble")
MODEL_DIR = Path(__file__).resolve().parents[1] / "runtime_cache" / "models"
MODEL_PATH = MODEL_DIR / "ensemble.joblib"
META_PATH = MODEL_DIR / "ensemble_meta.json"


class Preprocessor:
    """Winsorize + median impute + RobustScaler（仅在训练集拟合）。"""

    def __init__(self, lo: float = 0.01, hi: float = 0.99) -> None:
        self.lo = lo
        self.hi = hi
        self.clip_min: Optional[np.ndarray] = None
        self.clip_max: Optional[np.ndarray] = None
        self.median_: Optional[np.ndarray] = None
        self.scaler = RobustScaler()
        self.feature_names: List[str] = []

    def fit(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> "Preprocessor":
        self.feature_names = list(feature_names or [])
        self.clip_min = np.nanpercentile(X, self.lo * 100.0, axis=0)
        self.clip_max = np.nanpercentile(X, self.hi * 100.0, axis=0)
        Xc = np.clip(X, self.clip_min, self.clip_max)
        self.median_ = np.nanmedian(Xc, axis=0)
        self.median_ = np.where(np.isnan(self.median_), 0.0, self.median_)
        Xc = np.where(np.isnan(Xc), self.median_, Xc)
        self.scaler.fit(Xc)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.clip_min is None or self.median_ is None:
            return np.nan_to_num(X, nan=0.0)
        Xc = np.clip(X, self.clip_min, self.clip_max)
        Xc = np.where(np.isnan(Xc), self.median_, Xc)
        return self.scaler.transform(Xc)

    def transform_df(self, X: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
        arr = self.transform(X)
        cols = feature_names if feature_names else self.feature_names
        if not cols or len(cols) != arr.shape[1]:
            cols = [f"f{i}" for i in range(arr.shape[1])]
        return pd.DataFrame(arr, columns=cols)


def _rolling_rank(s: pd.Series, window: int = 12) -> pd.Series:
    return s.rolling(window, min_periods=max(5, window // 3)).rank(pct=True)


def _resolve_col(mat: pd.DataFrame, name: Optional[str]) -> Optional[pd.Series]:
    if not name:
        return None
    if name in mat.columns:
        return mat[name]
    if name.startswith("rank_") and name[5:] in mat.columns:
        return _rolling_rank(mat[name[5:]], 12)
    if name.startswith("delay1_") and name[7:] in mat.columns:
        return mat[name[7:]].shift(1)
    if name.startswith("delay3_") and name[7:] in mat.columns:
        return mat[name[7:]].shift(3)
    if name.startswith("atom_") and name[5:] in mat.columns:
        return mat[name[5:]]
    return None


def _compute_factor_feature(mat: pd.DataFrame, cfg: Dict[str, Any]) -> Optional[pd.Series]:
    ftype = cfg.get("type")
    if ftype in ("atom", "live_pm"):
        base = cfg.get("atom") or cfg.get("name")
        if isinstance(base, str) and base.startswith("atom_"):
            base = base[5:]
        if isinstance(base, str) and base.startswith("live_"):
            base = base[5:]
        if not base or base not in mat.columns:
            return None
        val = mat[base]
        transform = cfg.get("transform")
        if transform in ("rank12", "rank60"):
            val = _rolling_rank(val, 12)
        elif transform == "delay1":
            val = val.shift(1)
        elif transform == "delay3":
            val = val.shift(3)
        return val

    if ftype == "expr":
        left = _resolve_col(mat, cfg.get("left"))
        right = _resolve_col(mat, cfg.get("right"))
        op = cfg.get("op", "add")
        if left is None or right is None:
            return None
        if op == "add":
            return left + right
        if op == "sub":
            return left - right
        if op == "mul":
            return left * right
        if op == "div":
            return left / right.replace(0, np.nan)
    return None


def build_feature_matrix(
    df: pd.DataFrame,
    factor_configs: Optional[List[Dict[str, Any]]] = None,
) -> pd.DataFrame:
    mat = compute_atom_matrix(df)
    for cfg in factor_configs or []:
        if not cfg.get("enabled", True):
            continue
        if cfg.get("live_only") or cfg.get("type") == "live_pm":
            # live 无历史列时跳过，避免常数伪特征
            continue
        if cfg.get("type") == "atom" and not cfg.get("transform"):
            # 原始原子已在 mat 中
            continue
        name = cfg.get("name")
        if not name or name in mat.columns:
            continue
        try:
            feat = _compute_factor_feature(mat, cfg)
            if feat is not None:
                mat[name] = feat
        except Exception as e:
            logger.debug("factor %s compute failed: %s", name, e)

    # 仅因果 lag（与 atoms 现有列对齐）
    lag_bases = [c for c in ("ret_1", "ret_z_12", "ret_z_48", "rsi_dev_14", "ma_dev_20", "vol_chg_4") if c in mat.columns]
    for col in lag_bases:
        mat[f"{col}_lag1"] = mat[col].shift(1)
        mat[f"{col}_lag3"] = mat[col].shift(3)

    mat = mat.replace([np.inf, -np.inf], np.nan)
    return mat.loc[:, ~mat.columns.duplicated()]


def make_labels(close: pd.Series, horizon: int = 1) -> pd.Series:
    return (close.shift(-horizon) > close).astype(float)


def load_factor_configs(
    max_factors: int = 16,
    min_stability: float = 0.5,
    max_p_adj: float = 0.10,
) -> List[Dict[str, Any]]:
    """只加载 enabled 且通过 WF 稳健性门槛的因子（与 FactorEngine 对齐）。"""
    try:
        from factors.registry import FactorRegistry

        items = FactorRegistry().list_enabled()
        valid: List[Dict[str, Any]] = []
        for x in items:
            if x.get("live_only") or x.get("type") == "live_pm":
                continue
            st = float(x.get("stability") or 0)
            p_adj = float(x.get("p_adj") or 1.0)
            ssr = float(x.get("same_sign_ratio") or 0)
            if st < min_stability:
                continue
            if p_adj > max_p_adj and not (ssr >= 0.8 and abs(float(x.get("oos_rank_ic") or 0)) >= 0.02):
                continue
            valid.append(x)
        valid = sorted(
            valid,
            key=lambda x: float(x.get("quality") or abs(x.get("oos_rank_ic") or x.get("rank_ic") or 0)),
            reverse=True,
        )[:max_factors]
        logger.info(
            "ensemble load_factor_configs n=%d (min_st=%.2f max_p_adj=%.2f)",
            len(valid), min_stability, max_p_adj,
        )
        return valid
    except Exception as e:
        logger.debug("load factor configs failed: %s", e)
        return []


def _safe_auc(y_true: np.ndarray, p: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return 0.5
        return float(roc_auc_score(y_true, p))
    except Exception:
        return 0.5


def _default_base_models() -> Dict[str, Any]:
    models: Dict[str, Any] = {
        "logistic": LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced"),
        "rf": RandomForestClassifier(
            n_estimators=160,
            max_depth=5,
            min_samples_leaf=14,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }
    if LGBMClassifier is not None:
        models["lgbm"] = LGBMClassifier(
            n_estimators=160,
            learning_rate=0.03,
            num_leaves=8,
            max_depth=4,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.5,
            class_weight="balanced",
            random_state=42,
            verbosity=-1,
        )
    return models


def _optuna_tune_lgbm(X_df: pd.DataFrame, y: np.ndarray, cv, n_trials: int = 12) -> Dict[str, Any]:
    if not HAS_OPTUNA or LGBMClassifier is None:
        return {}

    def objective(trial: "optuna.Trial") -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 220),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 16),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 2.0, log=True),
            "class_weight": "balanced",
            "random_state": 42,
            "verbosity": -1,
        }
        scores = []
        for tr_idx, va_idx in cv.split(X_df):
            if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[va_idx])) < 2:
                continue
            m = LGBMClassifier(**params)
            m.fit(X_df.iloc[tr_idx], y[tr_idx])
            p = m.predict_proba(X_df.iloc[va_idx])[:, 1]
            scores.append(_safe_auc(y[va_idx], p))
        return float(np.mean(scores)) if scores else 0.5

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best.update({"class_weight": "balanced", "random_state": 42, "verbosity": -1})
    logger.info("optuna lgbm best_auc=%.4f params=%s", study.best_value, best)
    return best


def _optuna_tune_rf(X_df: pd.DataFrame, y: np.ndarray, cv, n_trials: int = 8) -> Dict[str, Any]:
    if not HAS_OPTUNA:
        return {}

    def objective(trial: "optuna.Trial") -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 240),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 8, 30),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, 0.8]),
            "class_weight": "balanced_subsample",
            "random_state": 42,
            "n_jobs": -1,
        }
        scores = []
        for tr_idx, va_idx in cv.split(X_df):
            if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[va_idx])) < 2:
                continue
            m = RandomForestClassifier(**params)
            m.fit(X_df.iloc[tr_idx], y[tr_idx])
            p = m.predict_proba(X_df.iloc[va_idx])[:, 1]
            scores.append(_safe_auc(y[va_idx], p))
        return float(np.mean(scores)) if scores else 0.5

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best.update({"class_weight": "balanced_subsample", "random_state": 42, "n_jobs": -1})
    logger.info("optuna rf best_auc=%.4f params=%s", study.best_value, best)
    return best


@dataclass
class EnsembleModel:
    models: Dict[str, Any] = field(default_factory=dict)
    feature_cols: List[str] = field(default_factory=list)
    weights: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    preprocessor: Any = None
    meta_model: Any = None
    factor_configs: List[Dict[str, Any]] = field(default_factory=list)

    def is_ready(self) -> bool:
        return bool(self.models) and bool(self.feature_cols)

    def _row_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        mat = build_feature_matrix(df, self.factor_configs)
        row = mat.iloc[[-1]]
        X = np.full((1, len(self.feature_cols)), np.nan, dtype=float)
        for i, c in enumerate(self.feature_cols):
            if c in row.columns:
                try:
                    v = row[c].iloc[0]
                    if pd.notna(v):
                        X[0, i] = float(v)
                except Exception:
                    pass
        if self.preprocessor is not None:
            return self.preprocessor.transform_df(X, self.feature_cols)
        return pd.DataFrame(np.nan_to_num(X, nan=0.0), columns=self.feature_cols)

    def predict_proba_up(self, df: pd.DataFrame) -> Tuple[float, Dict[str, Any]]:
        if not self.is_ready() or df is None or len(df) < 60:
            return 0.5, {"ready": False}

        X_df = self._row_matrix(df)
        probs: Dict[str, float] = {}
        for name, mdl in self.models.items():
            try:
                probs[name] = float(mdl.predict_proba(X_df)[0, 1])
            except Exception as e:
                try:
                    probs[name] = float(mdl.predict_proba(X_df.values)[0, 1])
                except Exception as e2:
                    logger.debug("model %s predict fail: %s / %s", name, e, e2)

        if not probs:
            return 0.5, {"ready": True, "error": "no_model_output"}

        if self.meta_model is not None and len(probs) == len(self.models):
            names = list(self.models.keys())
            member = np.array([[probs[n] for n in names]])
            try:
                p = float(np.clip(self.meta_model.predict_proba(member)[0, 1], 0.05, 0.95))
                return p, {"ready": True, "members": probs, "p_up": p, "stack": True}
            except Exception:
                pass

        wsum = 0.0
        acc = 0.0
        for name, p in probs.items():
            w = float(self.weights.get(name, 1.0))
            acc += w * p
            wsum += w
        p_up = float(np.clip(acc / max(wsum, 1e-9), 0.05, 0.95))
        return p_up, {"ready": True, "members": probs, "p_up": p_up, "stack": False}

    def save(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "models": self.models,
                "feature_cols": self.feature_cols,
                "weights": self.weights,
                "meta": self.meta,
                "preprocessor": self.preprocessor,
                "meta_model": self.meta_model,
                "factor_configs": self.factor_configs,
            },
            MODEL_PATH,
        )
        META_PATH.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls) -> "EnsembleModel":
        if not MODEL_PATH.exists():
            return cls()
        try:
            obj = joblib.load(MODEL_PATH)
            return cls(
                models=obj.get("models") or {},
                feature_cols=list(obj.get("feature_cols") or []),
                weights=dict(obj.get("weights") or {}),
                meta=dict(obj.get("meta") or {}),
                preprocessor=obj.get("preprocessor"),
                meta_model=obj.get("meta_model"),
                factor_configs=obj.get("factor_configs") or [],
            )
        except Exception as e:
            logger.warning("load ensemble failed: %s", e)
            return cls()


class EnsembleTrainer:
    def __init__(
        self,
        factor_configs: Optional[List[Dict[str, Any]]] = None,
        test_ratio: float = 0.2,
        min_rows: int = 200,
        tune: bool = True,
        n_trials_lgbm: int = 12,
        n_trials_rf: int = 8,
    ) -> None:
        self.factor_configs = factor_configs if factor_configs is not None else load_factor_configs()
        self.test_ratio = test_ratio
        self.min_rows = min_rows
        self.tune = tune
        self.n_trials_lgbm = n_trials_lgbm
        self.n_trials_rf = n_trials_rf

    @staticmethod
    def _oof_predictions(model: Any, X_df: pd.DataFrame, y: np.ndarray, cv) -> np.ndarray:
        oof = np.zeros(len(X_df), dtype=float)
        filled = np.zeros(len(X_df), dtype=bool)
        for tr_idx, va_idx in cv.split(X_df):
            if len(np.unique(y[tr_idx])) < 2:
                continue
            m = clone(model)
            m.fit(X_df.iloc[tr_idx], y[tr_idx])
            oof[va_idx] = m.predict_proba(X_df.iloc[va_idx])[:, 1]
            filled[va_idx] = True
        if not filled.all():
            mu = float(oof[filled].mean()) if filled.any() else 0.5
            oof[~filled] = mu
        return oof

    def train(self, df: pd.DataFrame) -> Dict[str, Any]:
        if df is None or len(df) < self.min_rows:
            return {
                "ok": False,
                "error": f"样本不足 need>={self.min_rows} got={0 if df is None else len(df)}",
            }

        if "vol" not in df.columns and "volume" in df.columns:
            df = df.copy()
            df["vol"] = df["volume"]

        logger.info(
            "ensemble train start bars=%d factors=%d tune=%s",
            len(df), len(self.factor_configs or []), self.tune and HAS_OPTUNA,
        )

        mat = build_feature_matrix(df, self.factor_configs)
        y = make_labels(df["close"].astype(float), horizon=1)
        data = mat.copy()
        data["y"] = y
        data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["y"])

        thresh = max(30, int(0.3 * len(data)))
        data = data.dropna(axis=1, thresh=thresh)
        data = data.loc[:, data.nunique(dropna=True) > 1]

        if len(data) < self.min_rows:
            return {"ok": False, "error": f"有效样本不足 {len(data)}"}

        feature_cols = [c for c in data.columns if c != "y"]
        y_all = data["y"].values.astype(int)
        logger.info("ensemble features=%d effective_rows=%d", len(feature_cols), len(data))

        cut = int(len(data) * (1.0 - self.test_ratio))
        cut = max(cut, int(len(data) * 0.65))
        cut = min(cut, len(data) - max(40, int(len(data) * 0.12)))

        data_tr = data.iloc[:cut].copy()
        data_te = data.iloc[cut:].copy()
        y_tr = y_all[:cut]
        y_te = y_all[cut:]

        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            return {"ok": False, "error": "训练集或测试集只有一个类别"}

        X_tr_raw = data_tr[feature_cols].values.astype(float)
        X_te_raw = data_te[feature_cols].values.astype(float)

        pre = Preprocessor().fit(X_tr_raw, feature_names=feature_cols)
        X_tr_df = pre.transform_df(X_tr_raw, feature_cols)
        X_te_df = pre.transform_df(X_te_raw, feature_cols)

        cv = make_cv(n_samples=len(y_tr), horizon=1)

        tuned: Dict[str, Any] = {"optuna": HAS_OPTUNA and self.tune}
        bases = _default_base_models()

        if self.tune and HAS_OPTUNA:
            try:
                lgbm_params = _optuna_tune_lgbm(X_tr_df, y_tr, cv, n_trials=self.n_trials_lgbm)
                if lgbm_params and LGBMClassifier is not None:
                    bases["lgbm"] = LGBMClassifier(**lgbm_params)
                    tuned["lgbm"] = lgbm_params
            except Exception as e:
                logger.warning("optuna lgbm failed: %s", e)
            try:
                rf_params = _optuna_tune_rf(X_tr_df, y_tr, cv, n_trials=self.n_trials_rf)
                if rf_params:
                    bases["rf"] = RandomForestClassifier(**rf_params)
                    tuned["rf"] = rf_params
            except Exception as e:
                logger.warning("optuna rf failed: %s", e)
        elif self.tune and not HAS_OPTUNA:
            logger.info("optuna not installed — using conservative defaults")
            tuned["note"] = "optuna_missing_use_defaults"

        oofs: Dict[str, np.ndarray] = {}
        for name, base in bases.items():
            try:
                oofs[name] = self._oof_predictions(base, X_tr_df, y_tr, cv)
            except Exception as e:
                logger.warning("OOF %s failed: %s", name, e)

        if not oofs:
            return {"ok": False, "error": "全部基模型 OOF 失败"}

        names = list(oofs.keys())
        OOF = np.column_stack([oofs[n] for n in names])
        stacker = LogisticRegression(C=0.5, max_iter=500)
        stacker.fit(OOF, y_tr)

        final_models: Dict[str, Any] = {}
        for name in names:
            final_models[name] = clone(bases[name]).fit(X_tr_df, y_tr)

        metrics: Dict[str, Any] = {}
        weights: Dict[str, float] = {}
        for name, mdl in final_models.items():
            p = mdl.predict_proba(X_te_df)[:, 1]
            pred = (p >= 0.5).astype(int)
            acc = float(accuracy_score(y_te, pred))
            auc = _safe_auc(y_te, p)
            brier = float(brier_score_loss(y_te, p))
            metrics[name] = {"accuracy": round(acc, 4), "auc": round(auc, 4), "brier": round(brier, 4)}
            oof_auc = _safe_auc(y_tr, oofs[name])
            weights[name] = max(0.1, oof_auc - 0.45)

        member_te = np.column_stack([final_models[n].predict_proba(X_te_df)[:, 1] for n in names])
        p_te = stacker.predict_proba(member_te)[:, 1]
        ens_pred = (p_te >= 0.5).astype(int)
        ens_acc = float(accuracy_score(y_te, ens_pred))
        ens_auc = _safe_auc(y_te, p_te)
        ens_brier = float(brier_score_loss(y_te, p_te))

        p_oof = stacker.predict_proba(OOF)[:, 1]
        oof_acc = float(accuracy_score(y_tr, (p_oof >= 0.5).astype(int)))
        oof_auc = _safe_auc(y_tr, p_oof)

        meta = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "n_features": len(feature_cols),
            "n_factors": len(self.factor_configs or []),
            "factor_names": [x.get("name") for x in (self.factor_configs or [])][:20],
            "feature_sample": feature_cols[:12],
            "members": metrics,
            "ensemble": {
                "accuracy": round(ens_acc, 4),
                "auc": round(ens_auc, 4),
                "brier": round(ens_brier, 4),
            },
            "oof_stack": {
                "accuracy": round(oof_acc, 4),
                "auc": round(oof_auc, 4),
            },
            "weights": {k: round(v, 4) for k, v in weights.items()},
            "cv_method": "purged_timeseriessplit_oof_stack",
            "n_splits": cv.get_n_splits(),
            "purge": cv.purge,
            "embargo": cv.embargo,
            "tuned": tuned,
            "has_optuna": HAS_OPTUNA,
            "test_holdout_ratio": round(len(y_te) / max(len(y_all), 1), 3),
        }

        model = EnsembleModel(
            models=final_models,
            feature_cols=feature_cols,
            weights=weights,
            meta=meta,
            preprocessor=pre,
            meta_model=stacker,
            factor_configs=list(self.factor_configs or []),
        )
        model.save()
        logger.info(
            "ensemble trained holdout_acc=%.3f holdout_auc=%.3f oof_auc=%.3f feats=%d factors=%d optuna=%s",
            ens_acc, ens_auc, oof_auc, len(feature_cols), len(self.factor_configs or []), HAS_OPTUNA and self.tune,
        )
        return {"ok": True, "meta": meta, "path": str(MODEL_PATH)}
