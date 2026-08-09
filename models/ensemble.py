"""轻量 Ensemble：Logistic + RandomForest，可热加载。"""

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from factors.atoms import compute_atom_matrix

logger = logging.getLogger("models.ensemble")
MODEL_DIR = Path(__file__).resolve().parents[1] / "runtime_cache" / "models"
MODEL_PATH = MODEL_DIR / "ensemble.joblib"
META_PATH = MODEL_DIR / "ensemble_meta.json"


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    mat = compute_atom_matrix(df)
    # 额外滞后
    for col in ("ret_1", "ret_z_20", "rsi_dev_14", "ma_dev_20", "vol_ratio_10_30"):
        if col in mat.columns:
            mat[f"{col}_lag1"] = mat[col].shift(1)
            mat[f"{col}_lag3"] = mat[col].shift(3)
    return mat.replace([np.inf, -np.inf], np.nan)


def make_labels(close: pd.Series, horizon: int = 1) -> pd.Series:
    return (close.shift(-horizon) > close).astype(float)


@dataclass
class EnsembleModel:
    models: Dict[str, Any] = field(default_factory=dict)
    feature_cols: List[str] = field(default_factory=list)
    weights: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def is_ready(self) -> bool:
        return bool(self.models) and bool(self.feature_cols)

    def predict_proba_up(self, df: pd.DataFrame) -> Tuple[float, Dict[str, Any]]:
        if not self.is_ready() or df is None or len(df) < 60:
            return 0.5, {"ready": False}
        mat = build_feature_matrix(df)
        row = mat.iloc[[-1]]
        for c in self.feature_cols:
            if c not in row.columns:
                row[c] = 0.0
        X = row[self.feature_cols].fillna(0.0).values
        probs = {}
        for name, mdl in self.models.items():
            try:
                p = float(mdl.predict_proba(X)[0, 1])
                probs[name] = p
            except Exception as e:
                logger.debug("model %s predict fail: %s", name, e)
        if not probs:
            return 0.5, {"ready": True, "error": "no_model_output"}
        wsum = 0.0
        acc = 0.0
        for name, p in probs.items():
            w = float(self.weights.get(name, 1.0))
            acc += w * p
            wsum += w
        p_up = float(np.clip(acc / max(wsum, 1e-9), 0.05, 0.95))
        return p_up, {"ready": True, "members": probs, "p_up": p_up}

    def save(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"models": self.models, "feature_cols": self.feature_cols, "weights": self.weights, "meta": self.meta},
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
            )
        except Exception as e:
            logger.warning("load ensemble failed: %s", e)
            return cls()


class EnsembleTrainer:
    def __init__(self, test_ratio: float = 0.2, min_rows: int = 200) -> None:
        self.test_ratio = test_ratio
        self.min_rows = min_rows

    def train(self, df: pd.DataFrame) -> Dict[str, Any]:
        if df is None or len(df) < self.min_rows:
            return {"ok": False, "error": f"样本不足 need>={self.min_rows} got={0 if df is None else len(df)}"}

        mat = build_feature_matrix(df)
        y = make_labels(df["close"].astype(float), horizon=1)
        data = mat.copy()
        data["y"] = y
        data = data.dropna()
        if len(data) < self.min_rows:
            return {"ok": False, "error": f"有效样本不足 {len(data)}"}

        feature_cols = [c for c in data.columns if c != "y"]
        X = data[feature_cols].values
        yv = data["y"].values.astype(int)
        cut = int(len(data) * (1.0 - self.test_ratio))
        cut = max(cut, int(len(data) * 0.6))
        X_tr, X_te = X[:cut], X[cut:]
        y_tr, y_te = yv[:cut], yv[cut:]

        models: Dict[str, Any] = {}
        weights: Dict[str, float] = {}

        logit = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, C=0.5, class_weight="balanced")),
        ])
        logit.fit(X_tr, y_tr)
        models["logistic"] = logit

        rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=6,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_tr, y_tr)
        models["rf"] = rf

        metrics = {}
        for name, mdl in models.items():
            p = mdl.predict_proba(X_te)[:, 1]
            pred = (p >= 0.5).astype(int)
            acc = float(accuracy_score(y_te, pred))
            try:
                auc = float(roc_auc_score(y_te, p))
            except Exception:
                auc = 0.5
            brier = float(brier_score_loss(y_te, p))
            metrics[name] = {"accuracy": round(acc, 4), "auc": round(auc, 4), "brier": round(brier, 4)}
            # 权重按 AUC
            weights[name] = max(0.1, auc - 0.45)

        # 集成测试
        p_ens = np.zeros(len(y_te))
        wsum = sum(weights.values()) or 1.0
        for name, mdl in models.items():
            p_ens += weights[name] * mdl.predict_proba(X_te)[:, 1]
        p_ens /= wsum
        ens_acc = float(accuracy_score(y_te, (p_ens >= 0.5).astype(int)))
        try:
            ens_auc = float(roc_auc_score(y_te, p_ens))
        except Exception:
            ens_auc = 0.5
        ens_brier = float(brier_score_loss(y_te, p_ens))

        meta = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "n_features": len(feature_cols),
            "members": metrics,
            "ensemble": {
                "accuracy": round(ens_acc, 4),
                "auc": round(ens_auc, 4),
                "brier": round(ens_brier, 4),
            },
            "weights": {k: round(v, 4) for k, v in weights.items()},
        }

        model = EnsembleModel(models=models, feature_cols=feature_cols, weights=weights, meta=meta)
        model.save()
        logger.info("ensemble trained acc=%.3f auc=%.3f n_te=%d", ens_acc, ens_auc, len(y_te))
        return {"ok": True, "meta": meta, "path": str(MODEL_PATH)}
