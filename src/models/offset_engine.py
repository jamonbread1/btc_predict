"""Offset 因子模型（LGBM 回归头）：预测未来 N 根 bar 的收益率（价格偏移）。

- 回归输出 → σ 标准化 z → 逻辑映射（val 集 Platt 校准 k/b）得 P(上涨)
- 信号强度 = |z| 在 val 集分布中的分位
- 「预期准确率」= 测试集（样本外）方向命中统计，如实展示样本/命中数

模型 joblib + meta.json 双产物原子写，加载走 mtime 缓存。
特征缩放器绑在模型对象上（BaseModel.set_feature_scaler），训练/推理同尺度。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.config import get_config
from src.models.tree_models import LightGBMModel

MODEL_PATH = Path("models_saved/offset_engine_model.joblib")
META_PATH = Path("models_saved/offset_engine_meta.json")
_lock = threading.RLock()
_cache: Dict[str, Any] = {"model_mtime": -1.0, "meta_mtime": -1.0, "model": None, "meta": None}


class OffsetFactorEngine:
    name = "LGBM offset 因子模型"

    def __init__(self, config=None):
        self.config = config or get_config()
        eng = (self.config.get_section("engines") or {}).get("offset", {}) or {}
        fwd_default = int((self.config.get_section("target") or {}).get("forward_periods", 3))
        self.forward_bars = int(eng.get("forward_bars", fwd_default) or fwd_default)
        self.n_estimators = int(eng.get("n_estimators", 800))
        self.model: Optional[LightGBMModel] = None
        self.sigma: float = 1.0     # val 残差 std（z 归一）
        self.k_logit: float = 3.0   # logistic 斜率（val 校准）
        self.b_logit: float = 0.0   # logistic 截距（val 校准）
        self.z_abs_pct_x: list = []
        self.z_abs_pct_v: list = []
        self.oos_: Dict[str, Any] = {}

    # ------------------------------------------------------------------ y
    def _make_y(self, df: pd.DataFrame) -> pd.Series:
        close = pd.to_numeric(df["close"], errors="coerce")
        return close.shift(-self.forward_bars) / (close + 1e-9) - 1.0

    # ------------------------------------------------------------------ fit
    def fit(self, df_train: pd.DataFrame, df_val: Optional[pd.DataFrame] = None) -> "OffsetFactorEngine":
        y_tr = self._make_y(df_train)
        tr_mask = y_tr.notna()
        if int(tr_mask.sum()) < 200:
            raise ValueError(f"offset 训练样本不足: {int(tr_mask.sum())}")
        # 按时间隔离早停与校准；在分界处清除标签可能跨界的样本。
        X_tr, y_tr = df_train[tr_mask], y_tr[tr_mask]
        X_va = y_va = None
        if df_val is not None and len(df_val) > self.forward_bars + 20:
            y_v = self._make_y(df_val)
            ref_X, ref_y = df_val[y_v.notna()], y_v.dropna()
            if len(ref_y) >= 100 + self.forward_bars:
                split = len(ref_y) // 2
                end = split - self.forward_bars
                if end >= 40:
                    X_va, y_va = ref_X.iloc[:end], ref_y.iloc[:end]
                    ref_X, ref_y = ref_X.iloc[split:], ref_y.iloc[split:]
        else:
            split = len(y_tr) - min(500, len(y_tr) // 5)
            ref_X, ref_y = X_tr.iloc[split:], y_tr.iloc[split:]
            end = split - self.forward_bars
            if end < 100:
                raise ValueError("offset 独立校准后训练样本不足")
            X_tr, y_tr = X_tr.iloc[:end], y_tr.iloc[:end]
        if len(ref_y) < 20:
            raise ValueError("offset 有效校准样本不足")

        eng = (self.config.get_section("engines") or {}).get("offset", {}) or {}
        params = {
            "n_estimators": self.n_estimators,
            "learning_rate": 0.03,
            "max_depth": 5,
            "num_leaves": 20,
            "min_child_samples": max(100, int(len(X_tr) * 0.003)),
            "objective": eng.get("objective", "regression"),
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
        }
        if params["objective"] == "huber":
            params["alpha"] = float(eng.get("huber_delta", 0.005))
        half_life = float(eng.get("half_life_bars", 0))
        weights = None
        if half_life > 0:
            weights = np.exp2(np.arange(1 - len(X_tr), 1) / half_life)
            weights /= weights.mean()
        self.model = LightGBMModel(task_type="regression", params=params)
        self.model.fit(X_tr, y_tr, X_va, y_va, sample_weight=weights)
        self.model.training_info_["n_calib"] = len(ref_y)

        pred = np.asarray(self.model.predict(ref_X), dtype=float)
        resid = ref_y.to_numpy(dtype=float) - pred
        self.sigma = float(np.std(resid)) or 1e-6
        if not np.isfinite(self.sigma) or self.sigma <= 1e-9:
            self.sigma = 1e-6
        z = pred / self.sigma
        y_up = (ref_y.to_numpy(dtype=float) > 0).astype(float)
        self._fit_logistic(z, y_up)
        pct_x = np.linspace(0, 100, 26)
        self.z_abs_pct_x = pct_x.tolist()
        self.z_abs_pct_v = np.percentile(np.abs(z), pct_x).tolist() if len(z) else []
        return self

    def _fit_logistic(self, z: np.ndarray, y_up: np.ndarray) -> None:
        try:
            from scipy.optimize import minimize

            def nll(theta):
                k, b = float(theta[0]), float(theta[1])
                if k <= 0 or k > 200:
                    return 1e6
                p = 1.0 / (1.0 + np.exp(-(k * np.clip(z, -8, 8) + b)))
                p = np.clip(p, 1e-7, 1 - 1e-7)
                return float(-(y_up * np.log(p) + (1 - y_up) * np.log(1 - p)).mean())

            res = minimize(nll, x0=np.array([3.0, 0.0]), method="Nelder-Mead",
                           options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-6})
            if res.success and np.isfinite(res.fun):
                self.k_logit, self.b_logit = float(res.x[0]), float(res.x[1])
                return
        except Exception:
            pass
        self.k_logit, self.b_logit = 3.0, 0.0

    # -------------------------------------------------------------- inference
    def _p_up_from_pred(self, pred: np.ndarray) -> np.ndarray:
        z = np.clip(pred / (self.sigma + 1e-12), -8, 8)
        return 1.0 / (1.0 + np.exp(-(self.k_logit * z + self.b_logit)))

    def predict_proba_up(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("offset 模型未就绪")
        df_in = self.model.scale_input_features(df)
        pred = np.asarray(self.model.predict(df_in), dtype=float)
        return self._p_up_from_pred(pred)

    def predict_one(self, df_feats_tail: pd.DataFrame) -> Optional[Dict[str, Any]]:
        if self.model is None or df_feats_tail is None or df_feats_tail.empty:
            return None
        df_in = self.model.scale_input_features(df_feats_tail)
        pred_ret = float(np.asarray(self.model.predict(df_in.tail(1)), dtype=float)[0])
        z = pred_ret / (self.sigma + 1e-12)
        p_up = float(self._p_up_from_pred(np.asarray([pred_ret]))[0])
        strength = float(np.interp(abs(z), self.z_abs_pct_v, self.z_abs_pct_x)) \
            if self.z_abs_pct_v else 0.0
        return {
            "engine": "offset",
            "pred_ret": round(pred_ret, 6),
            "z": round(float(z), 4),
            "prob_up": round(p_up, 4),
            "prob_down": round(1.0 - p_up, 4),
            "direction": "UP" if p_up >= 0.5 else "DOWN",
            "strength_pct": round(strength, 2),
        }

    # -------------------------------------------------------------- evaluate
    def evaluate(self, df: pd.DataFrame) -> Dict[str, Any]:
        if self.model is None or df is None or len(df) <= self.forward_bars + 5:
            return {}
        y = self._make_y(df)
        mask = y.notna().to_numpy()
        p_up = self.predict_proba_up(df)[mask]
        y_v = y.to_numpy()[mask]
        pred_up = p_up >= 0.5
        actual_up = y_v > 0
        hits = int((pred_up == actual_up).sum())
        n = int(mask.sum())
        pred_ret = np.asarray(self.model.predict(self.model.scale_input_features(df)), dtype=float)[mask]
        return {
            "horizon_bars": int(self.forward_bars),
            "n": n,
            "hits": hits,
            "acc": round(hits / n, 4) if n else None,
            "mae": round(float(np.abs(y_v - pred_ret).mean()), 6),
        }

    # -------------------------------------------------------------- artifacts
    def set_feature_scaler(self, scaler, feature_names):
        if self.model is not None:
            self.model.set_feature_scaler(scaler, feature_names)
        return self

    def save(self, oos: Optional[Dict[str, Any]] = None) -> None:
        import os
        if self.model is None:
            return
        if oos is not None:
            self.oos_ = dict(oos)
        self.model.save(MODEL_PATH)  # 原子 joblib
        meta = {
            "version": 1,
            "forward_bars": self.forward_bars,
            "sigma": self.sigma,
            "k_logit": self.k_logit,
            "b_logit": self.b_logit,
            "z_abs_pct_x": self.z_abs_pct_x,
            "z_abs_pct_v": self.z_abs_pct_v,
            "oos": self.oos_,
            "saved_at": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        }
        META_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = META_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, META_PATH)

    @classmethod
    def load_cached(cls, config=None):
        """返回 (engine, meta)。文件缺失/损坏返回 (None, None)。mtime 自动重载。"""
        with _lock:
            try:
                m_m = MODEL_PATH.stat().st_mtime
                m_j = META_PATH.stat().st_mtime
            except OSError:
                return None, None
            if (_cache.get("model") is not None
                    and m_m == _cache.get("model_mtime") and m_j == _cache.get("meta_mtime")):
                return _cache["model"], _cache["meta"]
            from src.models.base import BaseModel
            try:
                model = BaseModel.load(MODEL_PATH)
                meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            except Exception:
                return None, None
            eng = cls(config)
            eng.model = model
            eng.sigma = float(meta.get("sigma", 1.0))
            eng.k_logit = float(meta.get("k_logit", 3.0))
            eng.b_logit = float(meta.get("b_logit", 0.0))
            eng.z_abs_pct_x = list(meta.get("z_abs_pct_x", []))
            eng.z_abs_pct_v = list(meta.get("z_abs_pct_v", []))
            eng.oos_ = dict(meta.get("oos", {}))
            _cache.update(model=eng, meta=meta, model_mtime=m_m, meta_mtime=m_j)
            return eng, meta
