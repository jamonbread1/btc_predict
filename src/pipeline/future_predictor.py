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
    未来趋势 K线与走向预测引擎 (Future Candlestick Trajectory Predictor - 反诱多杀伤波浪版)
    - 结合 Chainlink 预言机基差 (Oracle Premium) 与 OKX 订单流 CVD 背离检测
    - 上线反诱多/诱空安全锁 (Anti-Trap Kill-Switch)：当合约定价偏离现货预言机呈现假向上冲高时，强制下修甚至转为下杀判断
    - 采用金融物理阻尼自回归波浪序列 (Damped Wave Reversion) 绘制未来 K线，彻底终结右端“全无脑连涨斜线”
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
        根据当前实时行情与预言机基差，生成具有防诱多避坑能力与均值波浪反转的未来预测 K线 DataFrame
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

        last_feat = df_feats.iloc[-1]
        vol_ref = float(last_feat.get("realized_vol", 0.002))
        vol_step = max(min(vol_ref * 0.04, 0.005), 0.001)

        # 1. 获取 Chainlink 预言机现货中位数及合约基差 bps (Oracle Premium)
        oracle_price = float(last_feat.get("chainlink_price", last_close))
        premium_bps = (last_close - oracle_price) / (oracle_price + 1e-9) * 10000.0
        
        # 获取微观 CVD 与主买卖单动势
        cvd_diff = float(last_feat.get("cvd_diff_1", 0.0))
        buy_sell_ratio = float(last_feat.get("buy_sell_ratio", 0.0))
        rsi_val = float(last_feat.get("rsi", 50.0))

        try:
            probas = active_model.predict_proba(df_feats.tail(1))
            prob_down = float(probas[0, 0])
            prob_neutral = float(probas[0, 1]) if probas.shape[1] > 2 else 0.2
            prob_up = float(probas[0, -1])
        except Exception:
            prob_up, prob_neutral, prob_down = 0.33, 0.34, 0.33

        # =========================================================================
        # 【反诱多/反诱空杀伤安全锁 (Anti-Trap Kill-Switch & Reality Check)】
        # 绝不盲从概率上升！当出现以下做空风险背离，强制截断看多并改写向右倾角为下探：
        # 1. 合约相对 Chainlink 预言机现货升水严重 (premium_bps > +1.2 bps)
        # 2. 当前处于超买位 (rsi > 66) 且订单流主卖盘出笼 (buy_sell_ratio < 0 或 cvd_diff < 0)
        # =========================================================================
        is_bull_trap = False
        is_bear_trap = False
        trap_reason = ""

        if premium_bps >= 1.2 or (premium_bps > 0.5 and (cvd_diff < 0 or buy_sell_ratio < -0.05)):
            is_bull_trap = True
            trap_reason = f"预言机溢价 +{premium_bps:.1f}bps 且主动卖盘加压，防范高位假阳回杀！"
            # 强迫改写概率，主导下跌防洗
            prob_down = max(prob_down, prob_up + 0.18)
            prob_up = max(0.05, prob_up - 0.25)
            pred_dir = "DOWN"
            net_drift = -0.0022
        elif premium_bps <= -1.8 and (cvd_diff > 0 or rsi_val < 32):
            is_bear_trap = True
            trap_reason = f"现货预言机严重折价 {premium_bps:.1f}bps，触及强支撑回归需求！"
            prob_up = max(prob_up, prob_down + 0.18)
            prob_down = max(0.05, prob_down - 0.25)
            pred_dir = "UP"
            net_drift = 0.0022
        else:
            diff_up_down = prob_up - prob_down
            if abs(diff_up_down) < 0.12 or max(prob_up, prob_down) < 0.44:
                pred_dir = "NEUTRAL"
                net_drift = -0.0002 if premium_bps > 0 else 0.0002
            elif diff_up_down > 0:
                pred_dir = "UP"
                net_drift = min(diff_up_down * 0.0024, 0.0018)
            else:
                pred_dir = "DOWN"
                net_drift = max(diff_up_down * 0.0024, -0.0018)

        future_records = []
        curr_price = last_close
        curr_ts = last_ts

        # =========================================================================
        # 【双向交替自回归波浪发生器 (Wave-Reverting Candlestick Generator)】
        # 加入三角正弦波位与预言机中点引力，还原金融真实震荡、探高及受阻回阴波浪！
        # =========================================================================
        oracle_pull_factor = (oracle_price - last_close) / (last_close + 1e-9)

        for i in range(1, n_future_bars + 1):
            curr_ts = curr_ts + pd.Timedelta(minutes=5)
            open_p = curr_price
            
            # 指数衰减 (decay) + 预言机均线向中反拉 + 自然交错波浪相位 (wave_phase)
            decay = np.exp(-0.28 * i)
            wave_phase = np.sin(i * 1.5) * 0.0007 if pred_dir == "NEUTRAL" else np.sin(i * 1.2) * 0.0005
            
            step_ret = (
                net_drift * decay
                + (oracle_pull_factor * 0.12) * (1.0 - decay)
                + wave_phase
                + np.random.normal(0, vol_step * 0.25)
            )
            close_p = round(open_p * (1.0 + step_ret), 2)
            
            # 区间上下震荡极值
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
                "confidence": round(max(prob_up, prob_down, prob_neutral) * 100.0, 1),
                "is_bull_trap": is_bull_trap,
                "is_bear_trap": is_bear_trap,
                "trap_reason": trap_reason
            })
            curr_price = close_p

        return pd.DataFrame(future_records)
