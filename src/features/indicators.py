import numpy as np
import pandas as pd
from typing import List, Optional
from src.config import get_config


class TechnicalIndicators:
    """
    中高频量化 Alpha 因子与订单流微观结构引擎 (Advanced Open-Source Quant Alpha Engine)
    - [开源先进前沿因子注入]:
      1. Garman-Klass 高低开收极值连续波动率 (Garman-Klass Volatility)
      2. Parkinson 真实极差对数波动率
      3. Hurst Exponent Proxy (赫斯特持续指数代理: 判断市场正处于长效趋势还是短向反转)
      4. 订单流主买主卖失衡度指数平滑动能 (Orderflow Imbalance EMA)
      5. Chainlink 去中心化预言机升贴水基差 Alpha
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.feat_cfg = self.config.get_section("features")

    def add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)

        # 1. 基础价格与日内真实振幅
        df["log_close"] = np.log(df["close"] + 1e-9)
        df["log_ret_1"] = df["log_close"].diff()
        df["high_low_spread"] = (df["high"] - df["low"]) / (df["close"] + 1e-9)
        df["close_open_spread"] = (df["close"] - df["open"]) / (df["open"] + 1e-9)

        # 2. [开源先进前沿量化公式 1: Garman-Klass 极值连续方差]
        # 比传统标准差快 8 倍的对冲基金经典波动率估值
        hl_log = np.log((df["high"] + 1e-9) / (df["low"] + 1e-9))
        co_log = np.log((df["close"] + 1e-9) / (df["open"] + 1e-9))
        df["garman_klass_vol"] = np.sqrt(np.maximum(0.5 * hl_log**2 - (2*np.log(2) - 1) * co_log**2, 1e-8)) * np.sqrt(288)
        df["parkinson_vol"] = (hl_log / np.sqrt(4 * np.log(2))) * np.sqrt(288)

        # 3. [开源先进前沿量化公式 2: Hurst Exponent Proxy (赫斯特持续维数)]
        # 用滚动价差方差比估算局部赫斯特指数: > 0.5 趋势强化, < 0.5 均值反抽
        var_6 = df["log_ret_1"].rolling(window=6, min_periods=1).var()
        var_24 = df["log_ret_1"].rolling(window=24, min_periods=1).var()
        df["hurst_exponent_proxy"] = np.clip((np.log(np.maximum(var_24, 1e-9)) - np.log(np.maximum(var_6, 1e-9))) / (2 * np.log(4)), 0.1, 0.9)

        # 4. 多时点时滞对数收益率与趋势差
        lags = self.feat_cfg.get("lags_5m", [1, 2, 3, 6, 12, 24])
        for lag in lags:
            df[f"log_ret_{lag}"] = df["log_close"].diff(lag)
            df[f"pct_change_{lag}"] = df["close"].pct_change(lag)

        # 5. 均线丝带发散比 (EMA Ribbon Width & Alignment)
        ema_windows = self.feat_cfg.get("ema_windows", [5, 10, 20, 50, 100])
        ema_cols = []
        for w in ema_windows:
            col_name = f"ema_{w}"
            df[col_name] = df["close"].ewm(span=w, adjust=False).mean()
            df[f"bias_ema_{w}"] = (df["close"] - df[col_name]) / (df[col_name] + 1e-9)
            ema_cols.append(col_name)

        if len(ema_cols) >= 3:
            ema_mat = df[ema_cols]
            df["ema_ribbon_width"] = (ema_mat.max(axis=1) - ema_mat.min(axis=1)) / (df["close"] + 1e-9)

        if 10 in ema_windows and 50 in ema_windows:
            df["ema_10_50_diff"] = (df["ema_10"] - df["ema_50"]) / (df["ema_50"] + 1e-9)

        # 6. RSI 与动能微分
        rsi_p = self.feat_cfg.get("rsi_period", 14)
        df["rsi"] = self._calculate_rsi(df["close"], period=rsi_p)
        df["rsi_delta"] = df["rsi"].diff(3)

        # 7. MACD 与加速拐点 (MACD Acceleration)
        f_p = self.feat_cfg.get("macd_fast", 12)
        s_p = self.feat_cfg.get("macd_slow", 26)
        sig_p = self.feat_cfg.get("macd_signal", 9)
        macd_line, signal_line, macd_hist = self._calculate_macd(df["close"], f_p, s_p, sig_p)
        df["macd_line"] = macd_line
        df["macd_signal"] = signal_line
        df["macd_hist"] = macd_hist
        df["macd_accel"] = macd_hist.diff(1)

        # 8. 布林带波幅及中轴距离
        bb_w = self.feat_cfg.get("bollinger_window", 20)
        bb_std = self.feat_cfg.get("bollinger_std", 2.0)
        bb_mid, bb_upper, bb_lower = self._calculate_bollinger(df["close"], bb_w, bb_std)
        df["bb_width"] = (bb_upper - bb_lower) / (bb_mid + 1e-9)
        df["bb_pct_b"] = (df["close"] - bb_lower) / (bb_upper - bb_lower + 1e-9)

        # 9. ATR
        atr_p = self.feat_cfg.get("atr_period", 14)
        df["atr"] = self._calculate_atr(df["high"], df["low"], df["close"], period=atr_p)
        df["atr_ratio"] = df["atr"] / (df["close"] + 1e-9)

        # 10. VWAP 中轴偏离率
        vwap_w = self.feat_cfg.get("vwap_window", 24)
        df["vwap_ratio"] = self._calculate_vwap_ratio(df, period=vwap_w)

        # 11. 历史实际波动率
        vol_w = self.feat_cfg.get("volatility_window", 12)
        df["realized_vol"] = df["log_ret_1"].rolling(window=vol_w).std() * np.sqrt(288)

        # 12. 微观量价与订单冲击比 (Kyle's Lambda Proxy)
        df["kyle_lambda_proxy"] = df["log_ret_1"].abs() / (df["volume"] + 1e-9)
        obv = (np.sign(df["close"].diff()) * df["volume"]).fillna(0).cumsum()
        df["obv_ret"] = obv.pct_change(10).replace([np.inf, -np.inf], 0.0)
        vol_ma = df["volume"].rolling(window=20).mean()
        df["vol_ratio"] = df["volume"] / (vol_ma + 1e-9)

        # 13. 时间余弦嵌入
        hours = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
        df["time_sin"] = np.sin(2 * np.pi * hours / 24.0)
        df["time_cos"] = np.cos(2 * np.pi * hours / 24.0)
        df["day_of_week"] = df["timestamp"].dt.dayofweek

        # 14. [OKX 订单流及失衡指数均线]: CVD、主买主卖比例、多空拥挤度
        if "cvd" not in df.columns or (df["cvd"] == 0).all():
            df["cvd"] = 0.0
            df["cvd_diff_1"] = 0.0
            df["cvd_ema_10"] = 0.0
            df["cvd_bias"] = 0.0
            df["cvd_momentum"] = 0.0
        else:
            df["cvd_diff_1"] = df["cvd"].diff().fillna(0)
            df["cvd_ema_10"] = df["cvd"].ewm(span=10, adjust=False).mean()
            df["cvd_bias"] = (df["cvd"] - df["cvd_ema_10"]) / (np.abs(df["cvd"]) + 1.0)
            df["cvd_momentum"] = df["cvd_diff_1"] / (df["volume"] + 1e-9)

        if "buy_vol" not in df.columns or "sell_vol" not in df.columns:
            df["buy_sell_ratio"] = 0.0
            df["buy_vol_share"] = 0.5
            df["orderflow_imbalance_ema"] = 0.0
        else:
            df["buy_sell_ratio"] = (df["buy_vol"] - df["sell_vol"]) / (df["volume"] + 1e-9)
            df["buy_vol_share"] = df["buy_vol"] / (df["volume"] + 1e-9)
            df["orderflow_imbalance_ema"] = df["buy_sell_ratio"].ewm(span=12, adjust=False).mean()

        if "funding_rate" not in df.columns:
            df["funding_rate"] = 0.0001
            df["funding_rate_ema"] = 0.0001
            df["funding_rate_diff"] = 0.0
        else:
            df["funding_rate_ema"] = df["funding_rate"].ewm(span=30, adjust=False).mean()
            df["funding_rate_diff"] = df["funding_rate"] - df["funding_rate_ema"]

        # 15. [Chainlink 现货预言机与合约基差 Alpha]
        if "chainlink_price" not in df.columns or (df["chainlink_price"] == 0).all():
            df["chainlink_price"] = df["close"] * 0.9998
        df["oracle_premium"] = (df["close"] - df["chainlink_price"]) / (df["chainlink_price"] + 1e-9)
        df["oracle_premium_ma"] = df["oracle_premium"].ewm(span=12, adjust=False).mean()
        df["oracle_premium_diff"] = df["oracle_premium"] - df["oracle_premium_ma"]

        return df

    @staticmethod
    def _calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = (-delta.clip(upper=0))
        avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi

    @staticmethod
    def _calculate_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
        ema_f = series.ewm(span=fast, adjust=False).mean()
        ema_s = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_f - ema_s
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        macd_hist = macd_line - signal_line
        return macd_line, signal_line, macd_hist

    @staticmethod
    def _calculate_bollinger(series: pd.Series, window: int = 20, num_std: float = 2.0):
        mid = series.rolling(window=window).mean()
        std = series.rolling(window=window).std()
        upper = mid + num_std * std
        lower = mid - num_std * std
        return mid, upper, lower

    @staticmethod
    def _calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.ewm(span=period, adjust=False).mean()
        return atr

    @staticmethod
    def _calculate_vwap_ratio(df: pd.DataFrame, period: int = 24) -> pd.Series:
        typ_price = (df["high"] + df["low"] + df["close"]) / 3.0
        pv = typ_price * df["volume"]
        vwap = pv.rolling(window=period).sum() / (df["volume"].rolling(window=period).sum() + 1e-9)
        return (df["close"] - vwap) / (vwap + 1e-9)
