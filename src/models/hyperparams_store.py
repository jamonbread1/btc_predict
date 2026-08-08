"""
持久化 / 加载 Optuna 调优后的子模型超参数，供实盘（在线重训、未来预测 warmup）复用。

落盘路径（按优先级读取）:
  1. models_saved/tuned_hyperparams.json   — 正式实盘入口
  2. data/processed/train_validate_report.json 的 tuned_params 字段 — 兼容旧训练报告
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.logger import get_logger

log = get_logger("models.hyperparams_store")

DEFAULT_PATH = Path("models_saved/tuned_hyperparams.json")
LEGACY_REPORT_PATH = Path("data/processed/train_validate_report.json")


def save_tuned_hyperparams(
    tuned: Dict[str, Dict[str, Any]],
    path: Optional[Path] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Path:
    out = path or DEFAULT_PATH
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    cleaned: Dict[str, Dict[str, Any]] = {}
    for name, params in (tuned or {}).items():
        if not params:
            continue
        key = str(name).lower().strip()
        if key in ("lgbm", "lightgbm"):
            key = "lightgbm"
        elif key in ("xgb", "xgboost"):
            key = "xgboost"
        elif key in ("cat", "catboost"):
            key = "catboost"
        safe = {}
        for k, v in dict(params).items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                safe[k] = v
            else:
                try:
                    safe[k] = float(v) if hasattr(v, "__float__") else str(v)
                except Exception:
                    continue
        if safe:
            cleaned[key] = safe

    payload = {
        "version": 1,
        "models": cleaned,
        "meta": meta or {},
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("tuned hyperparams saved → %s keys=%s", out, list(cleaned.keys()))
    return out


def load_tuned_hyperparams(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    candidates.extend([DEFAULT_PATH, LEGACY_REPORT_PATH])

    for p in candidates:
        if not p.exists():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("failed to read %s: %s", p, e)
            continue

        models: Dict[str, Any] = {}
        if isinstance(raw, dict):
            if "models" in raw and isinstance(raw["models"], dict):
                models = raw["models"]
            elif "tuned_params" in raw and isinstance(raw["tuned_params"], dict):
                models = raw["tuned_params"]
            else:
                if any(k in raw for k in ("lightgbm", "xgboost", "catboost", "lgbm", "xgb", "cat")):
                    models = raw

        out: Dict[str, Dict[str, Any]] = {}
        for name, params in models.items():
            if not isinstance(params, dict) or not params:
                continue
            key = str(name).lower().strip()
            if key in ("lgbm", "lightgbm"):
                key = "lightgbm"
            elif key in ("xgb", "xgboost"):
                key = "xgboost"
            elif key in ("cat", "catboost"):
                key = "catboost"
            else:
                continue
            out[key] = dict(params)

        if out:
            log.info("loaded tuned hyperparams from %s keys=%s", p, list(out.keys()))
            return out

    return {}


def build_ensemble_with_tuned(
    task_type: str = "classification",
    tuned: Optional[Dict[str, Dict[str, Any]]] = None,
    use_purged_cv: bool = True,
):
    from src.models.tree_models import LightGBMModel, XGBoostModel, CatBoostModel
    from src.models.ensemble import WeightedEnsemble

    params = tuned if tuned is not None else load_tuned_hyperparams()
    m1 = LightGBMModel(task_type=task_type, params=params.get("lightgbm") or None)
    m2 = XGBoostModel(task_type=task_type, params=params.get("xgboost") or None)
    m3 = CatBoostModel(task_type=task_type, params=params.get("catboost") or None)
    if params:
        log.info(
            "ensemble using tuned hyperparams: lgbm=%s xgb=%s cat=%s",
            bool(params.get("lightgbm")),
            bool(params.get("xgboost")),
            bool(params.get("catboost")),
        )
    else:
        log.info("ensemble using default hyperparams (no tuned file found)")
    return WeightedEnsemble([m1, m2, m3], task_type=task_type, use_purged_cv=use_purged_cv)
