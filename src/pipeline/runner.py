import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List

from src.config import get_config
from src.data.loader import DataLoader
from src.features.pipeline import FeaturePipeline
from src.models import (
    BaseModel,
    LightGBMModel,
    XGBoostModel,
    CatBoostModel,
    RandomForestModel,
    LSTMModel,
    WeightedEnsemble,
)
from src.backtest import BacktestEngine
from src.backtest.metrics import PerformanceMetrics


class PipelineRunner:
    """
    全链路智能预测与回测管线管理器 (End-to-End Prediction & Backtest Pipeline Runner)
    负责驱动数据导入、多周期特征工程、模型集成训练、测试集预测与策略绩效回测的统一执行。
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.loader = DataLoader(self.config)
        self.feature_pipeline = FeaturePipeline(self.config)
        self.backtester = BacktestEngine(self.config)
        self.model = None
        self.dataset_splits = {}
        self.backtest_results = {}

    def load_and_preprocess(self, file_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        1. 载入核心 5m 行情及各备用周期行情
        2. 全量特征计算与三重壁垒标注
        3. 时隙划分为 Train/Val/Test
        """
        print("🚀 [1/4] 开始加载 BTC-USDT-SWAP 5分钟主周期与跨周期数据...")
        main_df = self.loader.load_main_timeframe(file_path)
        print(f"   - 主数据已载入, shape: {main_df.shape}, 涵盖区间: {main_df['timestamp'].min()} 至 {main_df['timestamp'].max()}")

        print("🛠️ [2/4] 计算量化指标、动量振荡、布林带宽与三重壁垒标签...")
        df_feats = self.feature_pipeline.build_dataset(main_df)
        splits = self.feature_pipeline.split_and_scale(df_feats)

        print(f"   - 特征总数: {len(splits['features'])}, 训练集: {splits['train'].shape[0]} 笔, 验证集: {splits['val'].shape[0]} 笔, 测试集: {splits['test'].shape[0]} 笔")
        self.dataset_splits = splits
        return splits

    def train_model(self, model_type: Optional[str] = None) -> BaseModel:
        """
        根据指定的或 config 文件定义的算法类型构建并训练模型
        """
        if not self.dataset_splits:
            raise RuntimeError("请先运行 load_and_preprocess() 准备数据集!")

        train_cfg = self.config.get_section("training")
        m_type = (model_type or train_cfg.get("model_type", "ensemble")).lower()
        t_type = self.config.get_section("target").get("type", "classification")

        print(f"🤖 [3/4] 启动 [{m_type.upper()}] 模型多架构训练工作流...")
        if m_type == "lightgbm":
            self.model = LightGBMModel(task_type=t_type)
        elif m_type == "xgboost":
            self.model = XGBoostModel(task_type=t_type)
        elif m_type == "catboost":
            self.model = CatBoostModel(task_type=t_type)
        elif m_type == "lstm":
            self.model = LSTMModel(task_type=t_type)
        elif m_type == "random_forest":
            self.model = RandomForestModel(task_type=t_type)
        elif m_type == "ensemble":
            # 聚合经典极速强力的前沿组合
            m1 = LightGBMModel(task_type=t_type)
            m2 = XGBoostModel(task_type=t_type)
            m3 = CatBoostModel(task_type=t_type)
            self.model = WeightedEnsemble([m1, m2, m3], task_type=t_type)
        else:
            raise ValueError(f"未知模型选项: {m_type}")

        df_tr = self.dataset_splits["train"]
        df_val = self.dataset_splits["val"]
        self.model.fit(df_tr, df_tr["target"], df_val, df_val["target"])

        # 保存训练完成的模型至 models_saved/
        out_model_path = Path("models_saved") / f"{m_type}_btc_5m_model.joblib"
        self.model.save(out_model_path)
        return self.model

    def evaluate_and_backtest(self) -> Dict[str, Any]:
        """
        在无未来的测试集 DataFrame 上完成一整套实际合约交易信号策略模拟
        """
        if self.model is None or not self.dataset_splits:
            raise RuntimeError("模型尚未训练! 请首先运行 train_model()!")

        print("📈 [4/4] 正在根据对未知测试集(Test Set)的预测执行 BTC 永续合约事件驱动策略回测...")
        df_test = self.dataset_splits["test"]
        preds = self.model.predict(df_test)

        bt_res = self.backtester.run(df_test, preds)
        self.backtest_results = bt_res

        # 输出清晰好看的标准控制台摘要
        metrics = bt_res["metrics"]
        print("\n" + "=" * 60)
        print("        📊 BTC-USDT-SWAP 5分钟量化预测策略回测成绩单")
        print("=" * 60)
        for key, value in metrics.items():
            print(f"  • {key.ljust(26)}: {value}")
        print("=" * 60 + "\n")

        # 将资金净值保存到 data/processed/ 供稍后页面和二次探查分析使用
        out_dir = Path("data/processed")
        out_dir.mkdir(parents=True, exist_ok=True)
        bt_res["equity_df"].to_csv(out_dir / "backtest_equity_curve.csv", index=False)
        print(f"💾 策略回测报告与组合净值表已存入: {out_dir / 'backtest_equity_curve.csv'}")

        return bt_res

    def run_all(self, file_path: Optional[str] = None, model_type: Optional[str] = None) -> Dict[str, Any]:
        """
        全生命周期自动贯通执行
        """
        self.load_and_preprocess(file_path)
        self.train_model(model_type)
        bt_res = self.evaluate_and_backtest()
        return {
            "splits": self.dataset_splits,
            "model": self.model,
            "backtest": bt_res
        }
