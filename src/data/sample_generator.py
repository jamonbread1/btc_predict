import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path


def generate_synthetic_btc_data(
    start_date: str = "2025-01-01 00:00:00",
    n_periods: int = 50000,
    timeframe: str = "5m",
    initial_price: float = 58000.0,
    output_path: str = "data/raw/BTC-USDT-SWAP_5m.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """
    生成高拟真的加密货币 BTC-USDT-SWAP 5分钟 K线行情数据。
    包含：动量趋势、GARCH时变波动率、肥尾分布与日内交易量分布特性。
    """
    np.random.seed(seed)
    
    # 解析不同时序周期对分档的映射
    freq_map = {
        "1m": "1min",
        "5m": "5min",
        "15m": "15min",
        "30m": "30min",
        "1H": "1h",
        "1h": "1h",
        "2H": "2h",
        "4H": "4h",
        "12H": "12h",
        "1D": "1D",
        "1d": "1D"
    }
    pd_freq = freq_map.get(timeframe, "5min")
    
    start_dt = pd.to_datetime(start_date)
    timestamps = pd.date_range(start=start_dt, periods=n_periods, freq=pd_freq)

    # 1. 生成带有趋势切换与跳跃特征的收益率 (Regime-switching & GARCH-like volatility)
    returns = np.zeros(n_periods)
    volatility = np.zeros(n_periods)
    
    # 设定波动率基础
    base_vol = 0.0018 if timeframe == "5m" else 0.0050
    curr_vol = base_vol
    curr_trend = 0.00002  # 初始微小多头趋势
    
    for i in range(n_periods):
        # 每隔若干根K线随机切换多空趋势区间 (Market Regimes: Bull, Bear, Sideways)
        if np.random.rand() < 0.005:
            curr_trend = np.random.normal(0, 0.0001)
        # GARCH 波动率均值回复
        vol_shock = np.random.normal(0, base_vol * 0.1)
        curr_vol = max(base_vol * 0.3, 0.85 * curr_vol + 0.15 * base_vol + np.abs(vol_shock))
        
        # 带有 Student-T 肥尾与微小动量的对数收益率
        noise = np.random.standard_t(df=4) * curr_vol * 0.7
        returns[i] = curr_trend + noise

    # 2. 计算合成价格曲线 (Log price cumulative sum)
    log_prices = np.log(initial_price) + np.cumsum(returns)
    close_prices = np.exp(log_prices)
    
    # 3. 构造完美的 OHLCV 蜡烛图高低收开结构
    open_prices = np.zeros(n_periods)
    high_prices = np.zeros(n_periods)
    low_prices = np.zeros(n_periods)
    volume = np.zeros(n_periods)
    
    open_prices[0] = initial_price
    for i in range(n_periods):
        if i > 0:
            open_prices[i] = close_prices[i - 1]
        
        # Intra-bar 绝对价差
        high_spread = np.abs(np.random.exponential(scale=curr_vol * close_prices[i] * 0.5))
        low_spread = np.abs(np.random.exponential(scale=curr_vol * close_prices[i] * 0.5))
        
        high_prices[i] = max(open_prices[i], close_prices[i]) + high_spread
        low_prices[i] = min(open_prices[i], close_prices[i]) - low_spread
        
        # 成交量与绝对收益率以及日内高低波动强相关 (Volume-Volatility correlation)
        base_volume = 150.0  # BTC contract count / volume
        vol_multiplier = 1.0 + (high_prices[i] - low_prices[i]) / close_prices[i] * 200
        volume[i] = np.abs(np.random.normal(base_volume * vol_multiplier, base_volume * 0.3))

    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": np.round(open_prices, 2),
        "high": np.round(high_prices, 2),
        "low": np.round(low_prices, 2),
        "close": np.round(close_prices, 2),
        "volume": np.round(volume, 4)
    })

    if output_path:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_file, index=False)
        print(f"✅ 成功写入仿真 K线数据至: {out_file} (总数: {len(df)} 笔, 周期: {timeframe})")

    return df


if __name__ == "__main__":
    generate_synthetic_btc_data()
