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
    未来趋势 K线与走向预测引擎 (Future Candlestick Trajectory Predictor - 极高置信防误判优化版)
    - 上线反连续深跌诱空 / 连续长阳追涨阻断规则 (Consecutive Exhaustion Killer)
    - 大幅将发多/发空显著性界线提升至 >= 55.0% 且多空差异 >= 18% (消除 45% 左右的模糊误判)
    - 采用自回归阻尼金融波浪序列 (Damped Wave Reversion) 绘制未来区间
    """

    def __init__(self, model: Optional[BaseModel] = None, config=None):
        self.config = config or get_config()
        self.model = model
        self.loader = DataLoader(self.config)
        self.feature_pipeline = FeaturePipeline(self.config)
        self.model_save_path = Path("models_saved/ensemble_btc_5m_model.joblib")

    def _auto_warmup_fit(self, df_history: pd.DataFrame) -> BaseModel:
        print("⚡ [FutureTrendPredictor] 启动最近窗口快速自适应建模 (Auto-Warmup Fit)...")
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
        print(f"✅ [FutureTrendPredictor] 自动建树完成! 模型缓存至: {self.model_save_path}")
        return ensemble_model

    def predict_future_candles(
        self,
        df_history: pd.DataFrame,
        n_future_bars: int = 6,
        model: Optional[BaseModel] = None,
        auto_warmup: bool = True
    ) -> pd.DataFrame:
        """
        根据当前实时行情与预言机基差，生成具有强抗偏与震荡修复的未来预测 K线 DataFrame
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
        vol_step = max(min(vol_ref * 0.03, 0.004), 0.001)

        oracle_price = float(last_feat.get("chainlink_price", last_close))
        if oracle_price < 1000.0 or np.isnan(oracle_price):
            oracle_price = last_close
            premium_bps = 0.0
        else:
            premium_bps = (last_close - oracle_price) / (oracle_price + 1e-9) * 10000.0
            if abs(premium_bps) > 300.0:
                premium_bps = 0.0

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

        # 检查近期主表是否有强力单向大幅回击，杜绝“空后遇反抽却滞后看空”
        ret_1 = float(df_history["close"].pct_change().iloc[-1]) if len(df_history) > 1 else 0.0
        ret_2 = float(df_history["close"].pct_change(2).iloc[-1]) if len(df_history) > 2 else 0.0

        is_bull_trap = False
        is_bear_trap = False
        trap_reason = ""

        # =========================================================================
        # 【全息超跌/诱空/偏斜安全卫士 (Exhaustion & Anti-Trap Killer)】
        # 1. 在前1~2根刚出现强下挫或深跌 (ret_1 <= -0.0015 / -100余点) 时，
        #    除非看空概率确实超高(>= 65.0%)且由于巨大成交卖盘压顶，否则绝对不许顺跌盲追！
        #    强制直接把模糊的 DOWN 下杀剥离为 UP(反抽修复) 或 NEUTRAL(震荡底支撑)！
        # =========================================================================
        if ret_1 <= -0.0016 or (ret_2 <= -0.0028 and premium_bps <= -0.5):
            is_bear_trap = True
            trap_reason = "单周大跌幅已释放下杀动能，空头超卖区易发短强反击，已截断弱看空！"
            if prob_down < 0.65:
                pred_dir = "UP" if prob_up > 0.35 else "NEUTRAL"
                net_drift = 0.0018 if pred_dir == "UP" else 0.0001
            else:
                pred_dir = "DOWN"
                net_drift = -0.0015

        elif premium_bps >= 1.5 and (cvd_diff < 0 or buy_sell_ratio < -0.05):
            is_bull_trap = True
            trap_reason = f"现货预言机呈现 +{premium_bps:.1f}bps 升水且主动卖单加重，提防诱多洗损！"
            prob_down = max(prob_down, prob_up + 0.15)
            prob_up = max(0.05, prob_up - 0.20)
            pred_dir = "DOWN"
            net_drift = -0.0016

        elif premium_bps <= -2.0 and (cvd_diff > 0 or rsi_val < 30):
            is_bear_trap = True
            trap_reason = f"现货预言机严重折价 {premium_bps:.1f}bps，呈现超跌强反弹拐点！"
            prob_up = max(prob_up, prob_down + 0.15)
            prob_down = max(0.05, prob_down - 0.20)
            pred_dir = "UP"
            net_drift = 0.0016

        else:
            diff_up_down = prob_up - prob_down
            # 【提高判断极值门槛 —— 从原本 44% 提升到 >= 55.0% 且多空间距 >= 18.0%！】
            # 低于 55% 的模棱两可数值（例如 45.3%）一律归为 NEUTRAL 震荡，不再盲喊！
            if abs(diff_up_down) < 0.18 or max(prob_up, prob_down) < 0.55:
                pred_dir = "NEUTRAL"
                net_drift = 0.0001
            elif diff_up_down > 0:
                pred_dir = "UP"
                net_drift = min(diff_up_down * 0.0020, 0.0014)
            else:
                pred_dir = "DOWN"
                net_drift = max(diff_up_down * 0.0020, -0.0014)

        future_records = []
        curr_price = last_close
        curr_ts = last_ts

        for i in range(1, n_future_bars + 1):
            curr_ts = curr_ts + pd.Timedelta(minutes=5)
            open_p = curr_price
            
            decay = np.exp(-0.25 * i)
            wave_phase = np.sin(i * 1.5) * 0.0006
            
            step_ret = (
                net_drift * decay
                + wave_phase
                + np.random.normal(0, vol_step * 0.25)
            )
            step_ret = float(np.clip(step_ret, -0.0055, +0.0055))
            close_p = round(open_p * (1.0 + step_ret), 2)
            
            spread_high = abs(open_p * vol_step * 0.8)
            spread_low = abs(open_p * vol_step * 0.8)
            
            high_p = round(max(open_p, close_p) + spread_high, 2)
            low_p = round(min(open_p, close_p) - spread_low, 2)

            future_records.append({
                "timestamp": curr_ts,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "upper_band": round(high_p * 1.0012, 2),
                "lower_band": round(low_p * 0.9988, 2),
                "is_future": True,
                "pred_dir": pred_dir,
                "confidence": round(max(prob_up, prob_down, prob_neutral) * 100.0, 1),
                "is_bull_trap": is_bull_trap,
                "is_bear_trap": is_bear_trap,
                "trap_reason": trap_reason
            })
            curr_price = close_p

        return pd.DataFrame(future_records)
