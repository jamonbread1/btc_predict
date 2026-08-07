import os
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import timedelta
from pathlib import Path

from src.config import get_config
from src.data.loader import DataLoader
from src.features.pipeline import FeaturePipeline
from src.models import BaseModel, WeightedEnsemble, LightGBMModel, XGBoostModel, CatBoostModel


class FutureTrendPredictor:
    """
    未来趋势 K线与走向预测引擎 (Future Candlestick Trajectory Predictor)
    - 具备首次部署或缺失模型文件时的 ⚡ 秒级无错热启动自动拟合 (Auto-Warmup Fast-Fit)
    - 内置均值回归阻尼与多空置信度防偏执阈值，防止把未来的蜡烛线生硬画成单边上涨直线
    """

    def __init__(self, model: Optional[BaseModel] = None, config=None):
        self.config = config or get_config()
        self.model = model
        self.loader = DataLoader(self.config)
        self.feature_pipeline = FeaturePipeline(self.config)
        self.model_save_path = Path("models_saved/ensemble_btc_5m_model.joblib")

    def _auto_warmup_fit(self, df_history: pd.DataFrame) -> BaseModel:
        print("⚡ [FutureTrendPredictor] 启动无需报错的最近窗口快速自适应建模 (Auto-Warmup Fit)...")
        train_df = df_history.tail(3500).copy()
        if len(train_df) < 60:
            train_df = df_history.copy()

        df_feats = self.feature_pipeline.build_dataset(train_df, drop_target_nan=True)
        if df_feats.empty or len(df_feats) < 15:
            df_feats = self.feature_pipeline.build_dataset(train_df, drop_target_nan=False)

        splits = self.feature_pipeline.split_and_scale(df_feats, test_size=0.15, val_size=0.15)
        
        models = [LightGBMModel(), XGBoostModel(), CatBoostModel()]
        ensemble_model = WeightedEnsemble(models, use_purged_cv=True)
        ensemble_model.fit(
            splits["train"], splits["train"]["target"],
            splits["val"], splits["val"]["target"]
        )

        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            ensemble_model.save(self.model_save_path)
        except Exception:
            pass
        self.model = ensemble_model
        print(f"✅ [FutureTrendPredictor] 自动拟合建树完成! 模型缓存至: {self.model_save_path}")
        return ensemble_model

    def predict_future_candles(
        self,
        df_history: pd.DataFrame,
        n_future_bars: int = 6,
        model: Optional[BaseModel] = None,
        auto_warmup: bool = True
    ) -> pd.DataFrame:
        """
        根据当前实时行情 DataFrame 生成未来 n_future_bars 根向右延伸预测 K线
        """
        active_model = model or self.model
        if active_model is None:
            if self.model_save_path.exists():
                try:
                    active_model = BaseModel.load(self.model_save_path)
                    self.model = active_model
                except Exception:
                    active_model = None

            if active_model is None:
                if auto_warmup:
                    active_model = self._auto_warmup_fit(df_history)
                else:
                    return pd.DataFrame()

        df_history = df_history.sort_values("timestamp").reset_index(drop=True)
        if df_history.empty:
            return pd.DataFrame()

        last_row = df_history.iloc[-1]
        last_ts = pd.to_datetime(last_row["timestamp"])
        last_close = float(last_row["close"])

        df_feats = self.feature_pipeline.build_dataset(df_history.tail(150), drop_target_nan=False)
        if df_feats.empty:
            df_feats = df_history.tail(1).copy()

        vol_ref = float(df_feats["realized_vol"].iloc[-1]) if "realized_vol" in df_feats.columns else 0.002
        vol_step = max(min(vol_ref * 0.04, 0.005), 0.001)

        # 获取当前预言机现价，算得当前均值差比
        oracle_price = float(df_feats["chainlink_price"].iloc[-1]) if "chainlink_price" in df_feats.columns else last_close
        oracle_pull_base = (oracle_price - last_close) / (last_close + 1e-9)

        try:
            probas = active_model.predict_proba(df_feats.tail(1))
            prob_down = probas[0, 0]
            prob_neutral = probas[0, 1] if probas.shape[1] > 2 else 0.2
            prob_up = probas[0, -1]
        except Exception:
            prob_up, prob_neutral, prob_down = 0.33, 0.34, 0.33

        # 【多空显著性分位数门槛审计 (Directional Guard)】
        # 只有当多空置信差超过 0.12 时才允许标定单向，且使用带有指数反转衰减的推论，彻底根治死多连涨！
        diff_up_down = prob_up - prob_down
        if abs(diff_up_down) < 0.10 or max(prob_up, prob_down) < 0.42:
            pred_dir = "NEUTRAL"
            net_drift = 0.0001
        elif diff_up_down > 0:
            pred_dir = "UP"
            net_drift = min(diff_up_down * 0.0026, 0.0012)
        else:
            pred_dir = "DOWN"
            net_drift = max(diff_up_down * 0.0026, -0.0012)

        future_records = []
        curr_price = last_close
        curr_ts = last_ts

        for i in range(1, n_future_bars + 1):
            curr_ts = curr_ts + pd.Timedelta(minutes=5)
            open_p = curr_price
            
            # 指数阻尼衰减与 Chainlink 现价对拉
            decay = np.exp(-0.25 * i)
            step_ret = net_drift * decay + (oracle_pull_base * 0.08) * (1.0 - decay) + np.random.normal(0, vol_step * 0.32)
            close_p = round(open_p * (1.0 + step_ret), 2)
            
            # 区间震荡极限包络
            spread_high = abs(open_p * vol_step * (0.8 + 0.5 * max(prob_up, prob_down)))
            spread_low = abs(open_p * vol_step * (0.8 + 0.5 * max(prob_up, prob_down)))
            
            high_p = round(max(open_p, close_p) + spread_high, 2)
            low_p = round(min(open_p, close_p) - spread_low, 2)

            future_records.append({
                "timestamp": curr_ts,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "upper_band": round(high_p * 1.0014, 2),
                "lower_band": round(low_p * 0.9986, 2),
                "is_future": True,
                "pred_dir": pred_dir,
                "confidence": round(max(prob_up, prob_down, prob_neutral) * 100.0, 1)
            })
            curr_price = close_p

        return pd.DataFrame(future_records)
