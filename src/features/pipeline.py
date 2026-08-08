import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from sklearn.preprocessing import RobustScaler
from src.config import get_config
from src.features.indicators import TechnicalIndicators
from src.features.factor_engine import FactorEngine
from src.features.targets import TargetEngineer
from src.data.loader import DataLoader


class FeaturePipeline:
    """特征+标签加工：多周期 asof 合并 → 指标 → 因子引擎 → 三重壁垒标签 → ffill/bfill 清洗；
    split_and_scale 做时间切分并 RobustScaler（只用训练窗拟合，防泄露）。
    拟合好的 scaler 由调用方通过 model.set_feature_scaler 绑进模型对象，保证
    线上推理与训练同尺度（修复此前实盘用原始尺度特征配缩放阈值模型的错位）。"""

    def __init__(self, config=None):
        self.config = config or get_config()
        self.indicators = TechnicalIndicators(self.config)
        self.factor_engine = FactorEngine(self.config)
        self.target_engineer = TargetEngineer(self.config)
        self.loader = DataLoader(self.config)
        self.scaler = RobustScaler()
        self.feature_names: List[str] = []
        self._is_fitted = False

    def build_dataset(
        self,
        main_df: pd.DataFrame,
        aux_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        drop_target_nan: bool = True
    ) -> pd.DataFrame:
        """
        处理原始主 K线 DataFrame，输出完整包含技术因子与目标的 DataFrame
        """
        df = main_df.copy()
        if df.empty:
            return df

        # 1. 多时点及去中心化预言机对齐融合
        if self.config.get_section("features").get("multi_tf_merge", True):
            df = self.loader.merge_multi_timeframe_features(df, aux_dfs)

        # 2. 计算 Alpha 与技术指标
        df = self.indicators.add_all_features(df)

        # 2.5 因子引擎：微观结构/衍生品/对账因子组（配置开关，缺外部数据时置 0）
        if self.config.get_section("features").get("use_factor_engine", True):
            try:
                df = self.factor_engine.build_factors(df)
            except Exception:
                import logging
                logging.getLogger("features.pipeline").warning("factor engine skipped", exc_info=True)

        # 3. 计算未来打标 target
        df = self.target_engineer.generate_targets(df)

        # 4. 安全清洗与连续缺失插值填充，绝对不使用全局粗暴 dropna()
        df = df.replace([np.inf, -np.inf], np.nan)

        # 保护前向和后向时滞产生的边缘空值
        df = df.ffill().bfill().fillna(0.0)

        if drop_target_nan and "target" in df.columns:
            df = df.dropna(subset=["target"]).reset_index(drop=True)
        else:
            df = df.reset_index(drop=True)

        return df

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        exclude_cols = {
            "timestamp", "open", "high", "low", "close", "volume",
            "target", "target_return", "target_log_return", "ts",
            # 回测执行用原始资金费率，不得进模型特征、不得被 scale
            "funding_rate_raw",
        }
        cols = [c for c in df.columns if c not in exclude_cols and np.issubdtype(df[c].dtype, np.number)]
        return cols

    def split_and_scale(
        self,
        df: pd.DataFrame,
        test_size: Optional[float] = None,
        val_size: Optional[float] = None
    ) -> Dict[str, pd.DataFrame]:
        train_cfg = self.config.get_section("training")
        test_pct = test_size if test_size is not None else float(train_cfg.get("test_size", 0.15))
        val_pct = val_size if val_size is not None else float(train_cfg.get("val_size", 0.15))

        n = len(df)
        n_test = int(n * test_pct)
        n_val = int(n * val_pct)
        n_train = n - n_test - n_val

        if n_train <= 10:
            # 极小样本自适应容错
            n_train = max(int(n * 0.7), 1)
            n_val = max(int(n * 0.15), 1)
            n_test = n - n_train - n_val

        df_train = df.iloc[:n_train].copy().reset_index(drop=True)
        df_val = df.iloc[n_train:n_train + n_val].copy().reset_index(drop=True)
        df_test = df.iloc[n_train + n_val:].copy().reset_index(drop=True)

        # 保留未缩放的资金费率供回测扣费（模型仍可用缩放后的 funding_rate 特征）
        for part in (df_train, df_val, df_test):
            if "funding_rate" in part.columns:
                part["funding_rate_raw"] = pd.to_numeric(part["funding_rate"], errors="coerce").fillna(0.0)

        self.feature_names = self.get_feature_columns(df)
        scale_enabled = train_cfg.get("scale_features", True)

        if scale_enabled and self.feature_names and not df_train.empty:
            self.scaler.fit(df_train[self.feature_names])
            df_train[self.feature_names] = self.scaler.transform(df_train[self.feature_names])
            if not df_val.empty:
                df_val[self.feature_names] = self.scaler.transform(df_val[self.feature_names])
            if not df_test.empty:
                df_test[self.feature_names] = self.scaler.transform(df_test[self.feature_names])
            self._is_fitted = True

        return {
            "train": df_train,
            "val": df_val,
            "test": df_test,
            "features": self.feature_names
        }
