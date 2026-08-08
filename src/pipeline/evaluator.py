"""
本地训练 + 留出验证 / 模拟预测准确率报告
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from src.config import get_config
from src.data.loader import DataLoader
from src.features.pipeline import FeaturePipeline
from src.models import (
    BaseModel,
    CatBoostModel,
    LightGBMModel,
    WeightedEnsemble,
    XGBoostModel,
)
from src.models.tuner import HyperparameterTuner
from src.utils.logger import get_logger

log = get_logger("pipeline.evaluator")

CLASS_NAMES = {0: "DOWN", 1: "NEUTRAL", 2: "UP"}


def _align_proba(proba: np.ndarray, n_classes: int = 3) -> np.ndarray:
    if proba.ndim != 2:
        raise ValueError("proba must be 2d")
    if proba.shape[1] < n_classes:
        pad = np.zeros((proba.shape[0], n_classes - proba.shape[1]))
        proba = np.hstack([proba, pad])
    proba = np.clip(proba[:, :n_classes], 1e-7, 1.0)
    return proba / proba.sum(axis=1, keepdims=True)


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray, proba: Optional[np.ndarray] = None) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    mask_dir = np.isin(y_true, [0, 2])
    if mask_dir.sum() > 0:
        dir_acc = float(accuracy_score(y_true[mask_dir], y_pred[mask_dir]))
        same_side = ((y_true[mask_dir] == 2) & (y_pred[mask_dir] == 2)) | (
            (y_true[mask_dir] == 0) & (y_pred[mask_dir] == 0)
        )
        directional_hit = float(same_side.mean())
    else:
        dir_acc = float("nan")
        directional_hit = float("nan")

    mask_pred_dir = np.isin(y_pred, [0, 2])
    if mask_pred_dir.sum() > 0:
        when_predict_dir_acc = float(accuracy_score(y_true[mask_pred_dir], y_pred[mask_pred_dir]))
    else:
        when_predict_dir_acc = float("nan")

    out: Dict[str, Any] = {
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "directional_accuracy": round(dir_acc, 4) if dir_acc == dir_acc else None,
        "directional_hit_rate": round(directional_hit, 4) if directional_hit == directional_hit else None,
        "accuracy_when_predict_direction": round(when_predict_dir_acc, 4)
        if when_predict_dir_acc == when_predict_dir_acc
        else None,
        "n_samples": int(len(y_true)),
        "n_true_directional": int(mask_dir.sum()),
        "n_pred_directional": int(mask_pred_dir.sum()),
        "pred_distribution": {CLASS_NAMES.get(int(k), str(k)): int(v) for k, v in zip(*np.unique(y_pred, return_counts=True))},
        "true_distribution": {CLASS_NAMES.get(int(k), str(k)): int(v) for k, v in zip(*np.unique(y_true, return_counts=True))},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=["DOWN", "NEUTRAL", "UP"],
            zero_division=0,
            output_dict=True,
        ),
    }
    if proba is not None:
        proba = _align_proba(proba, 3)
        try:
            out["log_loss"] = round(float(log_loss(y_true, proba, labels=[0, 1, 2])), 4)
        except Exception:
            out["log_loss"] = None
    return out


class TrainValidateEvaluator:
    """
    时间序列切分：train 拟合（可选 Optuna 调子模型）→ val/test 报告准确率。
    可用 max_bars 截取最近一段做本地快速实验。
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.loader = DataLoader(self.config)
        self.feature_pipeline = FeaturePipeline(self.config)
        self.model: Optional[BaseModel] = None
        self.splits: Dict[str, Any] = {}
        self.tuned_params: Dict[str, Dict[str, Any]] = {}
        self.metrics: Dict[str, Any] = {}

    def run(
        self,
        file_path: Optional[str] = None,
        model_type: str = "ensemble",
        max_bars: Optional[int] = None,
        tune: Optional[bool] = None,
        n_trials: Optional[int] = None,
        save_model: bool = True,
    ) -> Dict[str, Any]:
        train_cfg = self.config.get_section("training")
        # tune 未显式指定时读 config.yaml training.tune_hyperparams（修复该配置键此前无效）
        if tune is None:
            tune = bool(train_cfg.get("tune_hyperparams", True))
        n_trials = n_trials if n_trials is not None else int(train_cfg.get("optuna_trials", 15))

        log.info("load data file=%s max_bars=%s", file_path, max_bars)
        main_df = self.loader.load_main_timeframe(file_path)
        if max_bars and len(main_df) > max_bars:
            main_df = main_df.tail(int(max_bars)).reset_index(drop=True)
            log.info("truncated to last %s bars", max_bars)

        log.info("bars=%s range=%s → %s", len(main_df), main_df["timestamp"].min(), main_df["timestamp"].max())
        df_feats = self.feature_pipeline.build_dataset(main_df, drop_target_nan=True)
        splits = self.feature_pipeline.split_and_scale(df_feats)
        self.splits = splits
        log.info(
            "split train/val/test=%s/%s/%s features=%s",
            len(splits["train"]),
            len(splits["val"]),
            len(splits["test"]),
            len(splits["features"]),
        )

        y_tr = splits["train"]["target"].astype(int)
        y_va = splits["val"]["target"].astype(int)
        y_te = splits["test"]["target"].astype(int)
        log.info("label dist train: %s", y_tr.value_counts().sort_index().to_dict())

        if tune and model_type in ("ensemble", "lightgbm", "xgboost", "catboost"):
            tuner = HyperparameterTuner(
                n_trials=n_trials,
                random_state=int(train_cfg.get("random_state", 42)),
                cv_folds=int(train_cfg.get("tune_cv_folds", 3)),
                embargo_bars=int(train_cfg.get("tune_embargo_bars", 24)),
            )
            if model_type == "ensemble":
                self.tuned_params = tuner.tune_ensemble_members(
                    splits["train"], y_tr, splits["val"], y_va
                )
            else:
                self.tuned_params = {model_type: tuner.tune(model_type, splits["train"], y_tr, splits["val"], y_va)}
            # 统一写入超参 store（live/warmup 复用的单一事实来源）
            from src.models.hyperparams_store import save_tuned_hyperparams
            save_tuned_hyperparams(
                self.tuned_params,
                meta={
                    "method": "optuna-purged-cv",
                    "cv_folds": tuner.cv_folds,
                    "embargo_bars": tuner.embargo_bars,
                    "n_trials": n_trials,
                    "best_scores": tuner.best_scores_,
                    "n_bars": int(len(main_df)),
                },
            )
        else:
            self.tuned_params = {}

        self.model = self._build_model(model_type, self.tuned_params)
        log.info("fitting model_type=%s tuned=%s", model_type, bool(self.tuned_params))
        self.model.fit(splits["train"], y_tr, splits["val"], y_va)
        # 训练/推理同尺度：把拟合好的 scaler 绑进模型对象随其保存
        if self.feature_pipeline._is_fitted:
            self.model.set_feature_scaler(self.feature_pipeline.scaler, splits["features"])

        report: Dict[str, Any] = {
            "model_type": model_type,
            "tune": tune,
            "n_trials": n_trials if tune else 0,
            "tuned_params": self.tuned_params,
            "n_bars": len(main_df),
            "n_train": len(splits["train"]),
            "n_val": len(splits["val"]),
            "n_test": len(splits["test"]),
            "time_range": {
                "start": str(main_df["timestamp"].min()),
                "end": str(main_df["timestamp"].max()),
            },
        }

        for split_name, df_s, y_s in (
            ("train", splits["train"], y_tr),
            ("val", splits["val"], y_va),
            ("test", splits["test"], y_te),
        ):
            pred = self.model.predict(df_s)
            try:
                proba = self.model.predict_proba(df_s)
            except Exception:
                proba = None
            metrics = score_predictions(y_s.values, pred, proba)
            report[f"metrics_{split_name}"] = metrics
            log.info(
                "[%s] accuracy=%.2f%% f1_macro=%.4f dir_hit=%s log_loss=%s",
                split_name,
                metrics["accuracy"] * 100,
                metrics["f1_macro"],
                metrics.get("directional_hit_rate"),
                metrics.get("log_loss"),
            )

        # 双引擎：LGBM offset 因子模型 + current_return_z 分桶统计引擎。
        # 各自拟合（train/val）、测试集样本外指标如实写入报告与产物。
        report["engines"] = self._fit_aux_engines(splits)

        self.metrics = report

        from src.utils.paths import processed_dir
        out_dir = processed_dir(self.config)
        report_path = out_dir / "train_validate_report.json"
        serializable = json.loads(json.dumps(report, default=str))
        report_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
        log.info("report written → %s", report_path)

        te = splits["test"].copy()
        te_pred = self.model.predict(te)
        te["pred"] = te_pred
        te["pred_dir"] = te["pred"].map(CLASS_NAMES)
        te["true_dir"] = te["target"].astype(int).map(CLASS_NAMES)
        te["correct"] = te["pred"] == te["target"].astype(int)
        detail_cols = [c for c in ["timestamp", "close", "true_dir", "pred_dir", "correct"] if c in te.columns]
        detail_path = out_dir / "test_prediction_detail.csv"
        te[detail_cols].to_csv(detail_path, index=False)
        log.info("test detail → %s (correct mean=%.4f)", detail_path, te["correct"].mean())

        if save_model and self.model is not None:
            model_path = Path("models_saved") / f"{model_type}_btc_5m_model.joblib"
            self.model.save(model_path)  # 原子保存
            report["model_path"] = str(model_path)
            # 若保存的是 live 用的集成模型，刷新进程内注册中心缓存
            if model_type == "ensemble":
                try:
                    from src.core.services import get_registry
                    get_registry().update(self.model)
                except Exception:
                    pass

        self._print_summary(report)
        return report

    def _fit_aux_engines(self, splits: Dict[str, Any]) -> Dict[str, Any]:
        """训练双引擎并保存产物。失败只记录，不影响主模型流程。"""
        out: Dict[str, Any] = {}
        eng_cfg = self.config.get_section("engines") or {}
        if not eng_cfg.get("dual_enabled", True):
            return out

        try:
            from src.models.stat_engine import StatBucketEngine
            se = StatBucketEngine(self.config)
            se.fit(splits["train"])
            m = se.evaluate(splits["test"])
            se.save(oos=m)
            out["stat"] = m
            log.info("[stat engine] OOS acc=%s n=%s", m.get("acc"), m.get("n"))
        except Exception as e:
            out["stat_error"] = str(e)
            log.warning("stat engine skipped: %s", e)

        try:
            from src.models.offset_engine import OffsetFactorEngine
            oe = OffsetFactorEngine(self.config)
            oe.fit(splits["train"], splits["val"])
            if self.feature_pipeline._is_fitted:
                oe.set_feature_scaler(self.feature_pipeline.scaler, splits["features"])
            m = oe.evaluate(splits["test"])
            oe.save(oos=m)
            out["offset"] = m
            log.info("[offset engine] OOS acc=%s n=%s mae=%s", m.get("acc"), m.get("n"), m.get("mae"))
        except Exception as e:
            out["offset_error"] = str(e)
            log.warning("offset engine skipped: %s", e)
        return out

    def _build_model(self, model_type: str, tuned: Dict[str, Dict[str, Any]]) -> BaseModel:
        t_type = self.config.get_section("target").get("type", "classification")
        mt = model_type.lower()
        if mt == "lightgbm":
            return LightGBMModel(task_type=t_type, params=tuned.get("lightgbm") or None)
        if mt == "xgboost":
            return XGBoostModel(task_type=t_type, params=tuned.get("xgboost") or None)
        if mt == "catboost":
            return CatBoostModel(task_type=t_type, params=tuned.get("catboost") or None)
        if mt == "ensemble":
            m1 = LightGBMModel(task_type=t_type, params=tuned.get("lightgbm") or None)
            m2 = XGBoostModel(task_type=t_type, params=tuned.get("xgboost") or None)
            m3 = CatBoostModel(task_type=t_type, params=tuned.get("catboost") or None)
            return WeightedEnsemble([m1, m2, m3], task_type=t_type, use_purged_cv=True)
        raise ValueError(f"unsupported model_type for evaluate: {model_type}")

    def _print_summary(self, report: Dict[str, Any]) -> None:
        print("\n" + "=" * 64)
        print("  本地训练 / 验证 / 测试 准确率报告")
        print("=" * 64)
        print(f"  model={report['model_type']}  tune={report['tune']}  trials={report['n_trials']}")
        print(f"  bars={report['n_bars']}  train/val/test={report['n_train']}/{report['n_val']}/{report['n_test']}")
        print(f"  range={report['time_range']['start']} → {report['time_range']['end']}")
        for split in ("train", "val", "test"):
            m = report.get(f"metrics_{split}", {})
            print(
                f"  [{split:5}] accuracy={m.get('accuracy', 0)*100:6.2f}%  "
                f"f1_macro={m.get('f1_macro')}  "
                f"dir_hit={m.get('directional_hit_rate')}  "
                f"log_loss={m.get('log_loss')}"
            )
        te = report.get("metrics_test", {})
        if te.get("confusion_matrix"):
            print("  test confusion [rows=true DOWN/NEU/UP, cols=pred]:")
            for row in te["confusion_matrix"]:
                print(f"    {row}")
        eng = report.get("engines", {})
        for key, label in (("offset", "LGBM offset 因子模型"), ("stat", "统计引擎")):
            m = eng.get(key)
            if m:
                print(f"  [{label}] OOS acc={m.get('acc')} n={m.get('n')} hits={m.get('hits')}")
        if report.get("tuned_params"):
            print("  tuned_params keys:", list(report["tuned_params"].keys()))
        print("=" * 64 + "\n")
