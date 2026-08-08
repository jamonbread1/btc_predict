import numpy as np
import pandas as pd
from typing import Optional
from pathlib import Path

from src.config import get_config
from src.data.loader import DataLoader
from src.features.pipeline import FeaturePipeline
from src.models import BaseModel, WeightedEnsemble, LightGBMModel, XGBoostModel, CatBoostModel


class FutureTrendPredictor:
    """Future trend candles: direction from model probs, amplitude from recent 5m range."""

    def __init__(self, model: Optional[BaseModel] = None, config=None, tuner=None):
        self.config = config or get_config()
        self.model = model
        self.loader = DataLoader(self.config)
        self.feature_pipeline = FeaturePipeline(self.config)
        self.model_save_path = Path("models_saved/ensemble_btc_5m_model.joblib")
        # tuner 由调用方注入（避免每次预测都新建实例触发建表写库）
        self._tuner = tuner

    def _get_tuner(self):
        if self._tuner is None:
            from src.core.services import get_tuner
            self._tuner = get_tuner()
        return self._tuner

    def _auto_warmup_fit(self, df_history: pd.DataFrame) -> BaseModel:
        print("\u26a1 [FutureTrendPredictor] Auto-Warmup Fit...")
        train_df = df_history.tail(3500).copy()
        if len(train_df) < 60:
            train_df = df_history.copy()

        df_feats = self.feature_pipeline.build_dataset(train_df, drop_target_nan=True)
        if df_feats.empty or len(df_feats) < 15:
            df_feats = self.feature_pipeline.build_dataset(train_df, drop_target_nan=False)

        splits = self.feature_pipeline.split_and_scale(df_feats, test_size=0.15, val_size=0.15)

        # LIVE: use Optuna-tuned hyperparams when available
        try:
            from src.models.hyperparams_store import build_ensemble_with_tuned, load_tuned_hyperparams
            tuned = load_tuned_hyperparams()
            if tuned:
                print(f"📦 [FutureTrendPredictor] load tuned hyperparams: {list(tuned.keys())}")
            ensemble_model = build_ensemble_with_tuned(task_type="classification", tuned=tuned, use_purged_cv=True)
        except Exception as e:
            print(f"\u26a0\ufe0f tuned hyperparams fallback: {e}")
            models = [LightGBMModel(), XGBoostModel(), CatBoostModel()]
            ensemble_model = WeightedEnsemble(models, use_purged_cv=True)

        ensemble_model.fit(
            splits["train"], splits["train"]["target"],
            splits["val"], splits["val"]["target"],
        )
        # 绑定训练用 scaler（随模型保存，推理侧 scale_input_features 使用）
        if self.feature_pipeline._is_fitted:
            ensemble_model.set_feature_scaler(self.feature_pipeline.scaler, splits["features"])

        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            ensemble_model.save(self.model_save_path)  # 原子保存
            from src.core.services import get_registry
            get_registry().update(ensemble_model)
        except Exception:
            pass
        self.model = ensemble_model
        print(f"\u2705 [FutureTrendPredictor] warmup done -> {self.model_save_path}")
        return ensemble_model

    def predict_future_candles(
        self,
        df_history: pd.DataFrame,
        n_future_bars: int = 6,
        model: Optional[BaseModel] = None,
        auto_warmup: bool = True,
    ) -> pd.DataFrame:
        active_model = model or self.model
        if active_model is None:
            # 优先走注册中心（含 mtime 自动重载，原子文件不会读到半个 pickle）
            try:
                from src.core.services import get_registry
                active_model = get_registry().get()
                if active_model is not None:
                    self.model = active_model
            except Exception:
                active_model = None
            if active_model is None:
                # 样本太少时三分类标签必然单类，warmup 无意义，直接返回空
                if auto_warmup and len(df_history) >= 120:
                    active_model = self._auto_warmup_fit(df_history)
                else:
                    return pd.DataFrame()

        df_history = df_history.sort_values("timestamp").reset_index(drop=True)
        if df_history.empty:
            return pd.DataFrame()

        last_row = df_history.iloc[-1]
        last_ts = pd.to_datetime(last_row["timestamp"])
        last_close = float(last_row["close"])

        df_feats = self.feature_pipeline.build_dataset(df_history.tail(400), drop_target_nan=False)
        if df_feats.empty:
            df_feats = df_history.tail(1).copy()

        last_feat = df_feats.iloc[-1]
        hist_tail = df_history.tail(96).copy()
        bar_range = (
            (hist_tail["high"] - hist_tail["low"]) / (hist_tail["close"] + 1e-9)
        ).replace([np.inf, -np.inf], np.nan).dropna()
        med_range = float(bar_range.median()) if len(bar_range) else 0.0008
        med_range = float(np.clip(med_range, 0.00025, 0.0035))
        atr_ratio = float(last_feat.get("atr_ratio", med_range))
        if not np.isfinite(atr_ratio) or atr_ratio <= 0:
            atr_ratio = med_range
        atr_ratio = float(np.clip(atr_ratio, 0.00025, 0.004))
        vol_step = float(np.clip(min(med_range, atr_ratio) * 0.55, 0.0002, 0.0012))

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
            # 模型训练在 RobustScaler 缩放空间里，推理必须先做同尺度变换
            # （scaler 训练时绑定进模型对象；旧模型无绑定则原样通过）
            df_in = active_model.scale_input_features(df_feats) \
                if hasattr(active_model, "scale_input_features") else df_feats
            probas = active_model.predict_proba(df_in.tail(1))
            prob_down = float(probas[0, 0])
            prob_neutral = float(probas[0, 1]) if probas.shape[1] > 2 else 0.2
            prob_up = float(probas[0, -1])
        except Exception:
            prob_up, prob_neutral, prob_down = 0.33, 0.34, 0.33

        ret_1 = float(df_history["close"].pct_change().iloc[-1]) if len(df_history) > 1 else 0.0
        ret_2 = float(df_history["close"].pct_change(2).iloc[-1]) if len(df_history) > 2 else 0.0

        # 陷阱防护阈值读 config.yaml signal 段
        sig_cfg = self.config.get_section("signal") or {}
        trap_ret_1 = float(sig_cfg.get("trap_ret_1", -0.0016))
        trap_ret_2 = float(sig_cfg.get("trap_ret_2", -0.0028))
        trap_premium = float(sig_cfg.get("trap_premium_bps", 1.5))
        discount_premium = float(sig_cfg.get("discount_premium_bps", -2.0))
        rsi_oversold = float(sig_cfg.get("rsi_oversold", 30.0))

        is_bull_trap = False
        is_bear_trap = False
        trap_reason = ""

        if ret_1 <= trap_ret_1 or (ret_2 <= trap_ret_2 and premium_bps <= -0.5):
            is_bear_trap = True
            trap_reason = "oversold guard"
            if prob_down < 0.65:
                pred_dir = "UP" if prob_up > 0.35 else "NEUTRAL"
                net_drift = 0.00055 if pred_dir == "UP" else 0.0
            else:
                pred_dir = "DOWN"
                net_drift = -0.00045
        elif premium_bps >= trap_premium and (cvd_diff < 0 or buy_sell_ratio < -0.05):
            is_bull_trap = True
            trap_reason = f"premium +{premium_bps:.1f}bps trap"
            prob_down = max(prob_down, prob_up + 0.15)
            prob_up = max(0.05, prob_up - 0.20)
            pred_dir = "DOWN"
            net_drift = -0.0005
        elif premium_bps <= discount_premium and (cvd_diff > 0 or rsi_val < rsi_oversold):
            is_bear_trap = True
            trap_reason = f"discount {premium_bps:.1f}bps bounce"
            prob_up = max(prob_up, prob_down + 0.15)
            prob_down = max(0.05, prob_down - 0.20)
            pred_dir = "UP"
            net_drift = 0.0005
        else:
            # 普通分支：方向门槛统一走 SignalEngine（config signal 段），幅度沿用原公式
            from src.core.signal_engine import SignalEngine
            sig = SignalEngine.from_config(self.config).decide([prob_down, prob_neutral, prob_up])
            pred_dir = sig.direction
            diff_up_down = prob_up - prob_down
            if pred_dir == "UP":
                net_drift = min(diff_up_down * 0.0008, 0.00055)
            elif pred_dir == "DOWN":
                net_drift = max(diff_up_down * 0.0008, -0.00055)
            else:
                net_drift = 0.0

        drift_offset = 0.0
        try:
            drift_offset = self._get_tuner().get_residual_bias_offset()
        except Exception:
            pass

        rng = np.random.RandomState(int(last_ts.timestamp()) % (2**31 - 1))
        conf = float(max(prob_up, prob_down, prob_neutral))
        conf_scale = float(np.clip((conf - 0.40) / 0.40, 0.15, 1.0))
        residual_rel = 0.0
        if abs(drift_offset) > 1e-9:
            residual_rel = float(np.clip(drift_offset / (last_close + 1e-9), -0.0008, 0.0008))

        future_records = []
        curr_price = last_close
        curr_ts = last_ts
        target_price = last_close * (1.0 + net_drift * n_future_bars * 0.65 * conf_scale)

        for i in range(1, n_future_bars + 1):
            curr_ts = curr_ts + pd.Timedelta(minutes=5)
            open_p = curr_price
            w = i / float(n_future_bars)
            path_p = last_close + (target_price - last_close) * w
            noise = rng.normal(0, vol_step * 0.18 * conf_scale)
            wave = np.sin(i * 1.2) * vol_step * 0.12 * conf_scale
            close_p = path_p * (1.0 + noise + wave) - last_close * residual_rel * (1.0 - w)
            max_step = vol_step * 1.15
            step_ret = (close_p - open_p) / (open_p + 1e-9)
            step_ret = float(np.clip(step_ret, -max_step, max_step))
            close_p = round(open_p * (1.0 + step_ret), 2)

            body = abs(close_p - open_p)
            wick = open_p * vol_step * (0.35 + 0.25 * conf_scale)
            high_p = round(max(open_p, close_p) + max(wick * 0.4, body * 0.15), 2)
            low_p = round(min(open_p, close_p) - max(wick * 0.4, body * 0.15), 2)

            band_w = open_p * vol_step * (0.9 + 0.35 * w) * (0.5 + 0.5 * conf_scale)
            band_w = min(band_w, open_p * med_range * 2.2)
            mid = (high_p + low_p) / 2.0
            upper_band = round(mid + band_w, 2)
            lower_band = round(mid - band_w, 2)

            future_records.append({
                "timestamp": curr_ts,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "upper_band": upper_band,
                "lower_band": lower_band,
                "is_future": True,
                "pred_dir": pred_dir,
                "confidence": round(conf * 100.0, 1),
                "is_bull_trap": is_bull_trap,
                "is_bear_trap": is_bear_trap,
                "trap_reason": trap_reason,
            })
            curr_price = close_p

        return pd.DataFrame(future_records)
