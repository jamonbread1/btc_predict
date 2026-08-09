"""Ensemble：Logistic + RF (+可选 LGBM)，接入挖掘因子，时序 OOF 堆叠。"""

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
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover
    LGBMClassifier = None  # type: ignore

from factors.atoms import compute_atom_matrix

logger = logging.getLogger("models.ensemble")
MODEL_DIR = Path(__file__).resolve().parents[1] / "runtime_cache" / "models"
MODEL_PATH = MODEL_DIR / "ensemble.joblib"
META_PATH = MODEL_DIR / "ensemble_meta.json"


class Preprocessor:
    """Winsorize + median impute + RobustScaler（训练集拟合）。"""

    def __init__(self, lo: float = 0.01, hi: float = 0.99) -> None:
        self.lo = lo
        self.hi = hi
        self.clip_min: Optional[np.ndarray] = None
        self.clip_max: Optional[np.ndarray] = None
        self.median_: Optional[np.ndarray] = None
        self.scaler = RobustScaler()

    def fit(self, X: np.ndarray) -> "Preprocessor":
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


def _rolling_rank_last(s: pd.Series, window: int = 60) -> pd.Series:
    return s.rolling(window, min_periods=max(20, window // 3)).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1],
        raw=False,
    )


def _resolve_col(mat: pd.DataFrame, name: Optional[str]) -> Optional[pd.Series]:
    if not name:
        return None
    if name in mat.columns:
        return mat[name]
    if name.startswith("rank_") and name[5:] in mat.columns:
        return _rolling_rank_last(mat[name[5:]])
    if name.startswith("delay3_") and name[7:] in mat.columns:
        return mat[name[7:]].shift(3)
    if name.startswith("atom_") and name[5:] in mat.columns:
        return mat[name[5:]]
    return None


def _compute_factor_feature(mat: pd.DataFrame, cfg: Dict[str, Any]) -> Optional[pd.Series]:
    ftype = cfg.get("type")
    if ftype == "atom":
        base = cfg.get("atom") or cfg.get("name")
        if isinstance(base, str) and base.startswith("atom_"):
            base = base[5:]
        if not base or base not in mat.columns:
            return None
        val = mat[base]
        transform = cfg.get("transform")
        if transform == "rank60":
            val = _rolling_rank_last(val)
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
        if cfg.get("type") == "atom" and not cfg.get("transform"):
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

    for col in ("ret_1", "ret_z_20", "ret_z_40", "rsi_dev_14", "ma_dev_20", "vol_ratio_10_30"):
        if col in mat.columns:
            mat[f"{col}_lag1"] = mat[col].shift(1)
            mat[f"{col}_lag3"] = mat[col].shift(3)

    mat = mat.replace([np.inf, -np.inf], np.nan)
    return mat.loc[:, ~mat.columns.duplicated()]


def make_labels(close: pd.Series, horizon: int = 1) -> pd.Series:
    return (close.shift(-horizon) > close).astype(float)


def load_factor_configs() -> List[Dict[str, Any]]:
    try:
        from factors.registry import FactorRegistry

        items = FactorRegistry().list_enabled()
        items = sorted(
            items,
            key=lambda x: abs(float(x.get("oos_rank_ic") or x.get("rank_ic") or 0)),
            reverse=True,
        )[:20]
        return items
    except Exception as e:
        logger.debug("load factor configs failed: %s", e)
        return []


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

    def predict_proba_up(self, df: pd.DataFrame) -> Tuple[float, Dict[str, Any]]:
        if not self.is_ready() or df is None or len(df) < 60:
            return 0.5, {"ready": False}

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
            X = self.preprocessor.transform(X)
        else:
            X = np.where(np.isnan(X), 0.0, X)

        probs: Dict[str, float] = {}
        for name, mdl in self.models.items():
            try:
                probs[name] = float(mdl.predict_proba(X)[0, 1])
            except Exception as e:
                logger.debug("model %s predict fail: %s", name, e)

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
    ) -> None:
        self.factor_configs = factor_configs if factor_configs is not None else load_factor_configs()
        self.test_ratio = test_ratio
        self.min_rows = min_rows

    @staticmethod
    def _base_models() -> Dict[str, Any]:
        models: Dict[str, Any] = {
            "logistic": LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced"),
            "rf": RandomForestClassifier(
                n_estimators=180,
                max_depth=5,
                min_samples_leaf=12,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        }
        if LGBMClassifier is not None:
            models["lgbm"] = LGBMClassifier(
                n_estimators=180,
                learning_rate=0.03,
                num_leaves=8,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight="balanced",
                random_state=42,
                verbosity=-1,
            )
        return models

    @staticmethod
    def _oof_predictions(model: Any, X: np.ndarray, y: np.ndarray, cv) -> np.ndarray:
        oof = np.zeros(len(X), dtype=float)
        for tr_idx, va_idx in cv.split(X):
            m = clone(model)
            m.fit(X[tr_idx], y[tr_idx])
            oof[va_idx] = m.predict_proba(X[va_idx])[:, 1]
        return oof

    def train(self, df: pd.DataFrame) -> Dict[str, Any]:
        if df is None or len(df) < self.min_rows:
            return {
                "ok": False,
                "error": f"样本不足 need>={self.min_rows} got={0 if df is None else len(df)}",
            }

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
        X_all = data[feature_cols].values.astype(float)
        y_all = data["y"].values.astype(int)

        cut = int(len(data) * (1.0 - self.test_ratio))
        cut = max(cut, int(len(data) * 0.6))
        X_tr, X_te = X_all[:cut], X_all[cut:]
        y_tr, y_te = y_all[:cut], y_all[cut:]

        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            return {"ok": False, "error": "训练集或测试集只有一个类别"}

        pre = Preprocessor().fit(X_tr)
        X_trp = pre.transform(X_tr)
        X_tep = pre.transform(X_te)

        n_splits = min(5, max(2, len(y_tr) // 80))
        cv = TimeSeriesSplit(n_splits=n_splits, gap=1)

        bases = self._base_models()
        oofs: Dict[str, np.ndarray] = {}
        for name, base in bases.items():
            try:
                oofs[name] = self._oof_predictions(base, X_trp, y_tr, cv)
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
            final_models[name] = clone(bases[name]).fit(X_trp, y_tr)

        metrics: Dict[str, Any] = {}
        weights: Dict[str, float] = {}
        for name, mdl in final_models.items():
            p = mdl.predict_proba(X_tep)[:, 1]
            pred = (p >= 0.5).astype(int)
            acc = float(accuracy_score(y_te, pred))
            try:
                auc = float(roc_auc_score(y_te, p))
            except Exception:
                auc = 0.5
            brier = float(brier_score_loss(y_te, p))
            metrics[name] = {"accuracy": round(acc, 4), "auc": round(auc, 4), "brier": round(brier, 4)}
            try:
                oof_auc = float(roc_auc_score(y_tr, oofs[name]))
            except Exception:
                oof_auc = 0.5
            weights[name] = max(0.1, oof_auc - 0.45)

        member_te = np.column_stack([final_models[n].predict_proba(X_tep)[:, 1] for n in names])
        p_te = stacker.predict_proba(member_te)[:, 1]
        ens_pred = (p_te >= 0.5).astype(int)
        ens_acc = float(accuracy_score(y_te, ens_pred))
        try:
            ens_auc = float(roc_auc_score(y_te, p_te))
        except Exception:
            ens_auc = 0.5
        ens_brier = float(brier_score_loss(y_te, p_te))

        meta = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "n_features": len(feature_cols),
            "n_factors": len(self.factor_configs or []),
            "feature_sample": feature_cols[:12],
            "members": metrics,
            "ensemble": {
                "accuracy": round(ens_acc, 4),
                "auc": round(ens_auc, 4),
                "brier": round(ens_brier, 4),
            },
            "weights": {k: round(v, 4) for k, v in weights.items()},
            "cv_method": "timeseriessplit_oof_stack",
            "n_splits": n_splits,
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
            "ensemble trained acc=%.3f auc=%.3f feats=%d factors=%d n_te=%d",
            ens_acc, ens_auc, len(feature_cols), len(self.factor_configs or []), len(y_te),
        )
        return {"ok": True, "meta": meta, "path": str(MODEL_PATH)}
