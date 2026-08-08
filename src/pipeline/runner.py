from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from src.backtest import BacktestEngine
from src.backtest.metrics import PerformanceMetrics
from src.config import get_config
from src.data.loader import DataLoader
from src.features.pipeline import FeaturePipeline
from src.models import (
    BaseModel,
    LightGBMModel,
    XGBoostModel,
    CatBoostModel,
    WeightedEnsemble,
)
from src.models.tuner import HyperparameterTuner
from src.models.hyperparams_store import build_ensemble_with_tuned, load_tuned_hyperparams


class PipelineRunner:
    def __init__(self, config=None):
        self.config = config or get_config()
        self.loader = DataLoader(self.config)
        self.feature_pipeline = FeaturePipeline(self.config)
        self.backtester = BacktestEngine(self.config)
        self.model: Optional[BaseModel] = None
        self.dataset_splits: Dict[str, Any] = {}
        self.backtest_results: Dict[str, Any] = {}

    def load_and_preprocess(self, file_path: Optional[str] = None) -> Dict[str, Any]:
        # 修复：原来调用了不存在的 loader.load_csv
        df = self.loader.load_main_timeframe() if file_path is None else self.loader.load_single_file(file_path)
        feats = self.feature_pipeline.build_dataset(df)
        self.dataset_splits = self.feature_pipeline.split_and_scale(feats)
        return self.dataset_splits

    def train_model(self, model_type: Optional[str] = None) -> BaseModel:
        if not self.dataset_splits:
            raise RuntimeError("请先 load_and_preprocess")
        mt = (model_type or self.config.get_section("training").get("model_type", "lightgbm")).lower()
        t_type = self.config.get_section("target").get("type", "classification")
        train = self.dataset_splits["train"]
        val = self.dataset_splits["val"]

        if mt == "lightgbm":
            self.model = LightGBMModel(task_type=t_type)
        elif mt == "xgboost":
            self.model = XGBoostModel(task_type=t_type)
        elif mt == "catboost":
            self.model = CatBoostModel(task_type=t_type)
        elif mt == "ensemble":
            tuned = load_tuned_hyperparams()
            if tuned:
                print(f"📦 [PipelineRunner] 使用已优化超参: {list(tuned.keys())}")
            self.model = build_ensemble_with_tuned(task_type=t_type, tuned=tuned, use_purged_cv=True)
        else:
            raise ValueError(f"unsupported model_type: {model_type}")

        self.model.fit(train, train["target"], val, val["target"])
        return self.model

    def evaluate_and_backtest(self) -> Dict[str, Any]:
        if self.model is None or not self.dataset_splits:
            raise RuntimeError("模型尚未训练! 请首先运行 train_model()!")

        print("📈 [4/4] 正在根据对未知测试集(Test Set)的预测执行 BTC 永续合约事件驱动策略回测...")
        df_test = self.dataset_splits["test"]
        preds = self.model.predict(df_test)
        try:
            proba = self.model.predict_proba(df_test)
            conf = proba.max(axis=1)
            thr = float(self.config.get_section("backtest").get("min_confidence", 0.55))
            preds = np.asarray(preds, dtype=float).copy()
            preds[conf < thr] = 1  # neutral
            n_dir = int(np.sum((preds == 0) | (preds == 2)))
            print(f"  信号过滤: conf>={thr:.2f} → 方向信号 {n_dir}/{len(preds)} 根")
        except Exception as e:
            print(f"  概率过滤跳过: {e}")

        bt_res = self.backtester.run(df_test, preds)
        self.backtest_results = bt_res

        metrics = bt_res["metrics"]
        print("\n" + "=" * 60)
        print("        📊 BTC-USDT-SWAP 5分钟量化预测策略回测成绩单")
        print("=" * 60)
        for key, value in metrics.items():
            print(f"  • {key.ljust(26)}: {value}")
        print("=" * 60 + "\n")

        from src.utils.paths import processed_dir
        out_dir = processed_dir(self.config)
        bt_res["equity_df"].to_csv(out_dir / "backtest_equity_curve.csv", index=False)
        print(f"💾 策略回测报告与组合净值表已存入: {out_dir / 'backtest_equity_curve.csv'}")
        return bt_res

    def run_all(self, file_path: Optional[str] = None, model_type: Optional[str] = None) -> Dict[str, Any]:
        self.load_and_preprocess(file_path)
        self.train_model(model_type)
        bt_res = self.evaluate_and_backtest()
        return {
            "splits": self.dataset_splits,
            "model": self.model,
            "backtest": bt_res,
        }
