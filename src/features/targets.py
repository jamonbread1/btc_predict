import numpy as np
import pandas as pd
from typing import Optional
from src.config import get_config


class TargetEngineer:
    """
    自适应量化标签打标器 (Dynamic Volatility-Scaled Target Engineer)
    1. 支持回归标签(未来对数收益率)
    2. 支持常规对称阈值分类
    3. 支持现代金融计量标杆：基于历史滚动波动率自适应弹性的 Triple-Barrier Labeling
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.target_cfg = self.config.get_section("target")

    def generate_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        在数据表 df 上计算生成目标列 `target` 与回归对应 `target_return`
        """
        df = df.copy()
        t_type = self.target_cfg.get("type", "classification")
        k = int(self.target_cfg.get("forward_periods", 3))
        thresh = float(self.target_cfg.get("threshold", 0.0015))

        # 基础未来对数与百分比变化
        df["target_return"] = (df["close"].shift(-k) - df["close"]) / (df["close"] + 1e-9)
        df["target_log_return"] = np.log((df["close"].shift(-k) + 1e-9) / (df["close"] + 1e-9))

        tb_cfg = self.target_cfg.get("triple_barrier", {})
        tb_enabled = tb_cfg.get("enabled", True)

        if t_type == "regression":
            df["target"] = df["target_log_return"]
        elif t_type == "classification":
            if tb_enabled:
                print("🎯 [TargetEngineer] 启用波动率自适应三重壁垒 (Dynamic Vol-Scaled Triple-Barrier) 打标算法...")
                df["target"] = self._apply_dynamic_triple_barrier(df, tb_cfg)
            else:
                conds = [
                    df["target_return"] > thresh,
                    df["target_return"] < -thresh
                ]
                choices = [2, 0]
                df["target"] = np.select(conds, choices, default=1)
        else:
            raise ValueError(f"不支持的目标属性: {t_type}")

        return df

    def _apply_dynamic_triple_barrier(self, df: pd.DataFrame, tb_cfg: dict) -> pd.Series:
        """
        基于当期滚动波动率自适应调节上下界的三重壁垒标记：
        - 高波动区间自动放宽止盈止损，防止剧烈震荡洗盘误触发
        - 低波动区间自动紧束区间，提高小区间抓波胜率
        """
        tp_base = float(tb_cfg.get("take_profit", 0.006))
        sl_base = float(tb_cfg.get("stop_loss", 0.003))
        max_bars = int(tb_cfg.get("max_holding_bars", 12))

        close_vals = df["close"].values
        high_vals = df["high"].values
        low_vals = df["low"].values
        
        # 计算 12 根 K线滑动真实回报标准差
        ret_1 = pd.Series(close_vals).pct_change().fillna(0.001)
        vol_per_bar = ret_1.rolling(window=12, min_periods=1).std().fillna(0.002).values

        n = len(close_vals)
        labels = np.ones(n, dtype=int)  # 默认 1 (中性/盘整)

        for i in range(n - max_bars):
            entry_price = close_vals[i]
            curr_vol = vol_per_bar[i]

            # 动态缩放止盈止损边界
            tp_dyn = max(tp_base, curr_vol * 1.8)
            sl_dyn = max(sl_base, curr_vol * 1.2)

            upper_bound = entry_price * (1.0 + tp_dyn)
            lower_bound = entry_price * (1.0 - sl_dyn)

            hit = False
            for step in range(1, max_bars + 1):
                idx = i + step
                hit_tp = high_vals[idx] >= upper_bound
                hit_sl = low_vals[idx] <= lower_bound

                if hit_tp and not hit_sl:
                    labels[i] = 2  # 触达止盈多头
                    hit = True
                    break
                elif hit_sl and not hit_tp:
                    labels[i] = 0  # 触达止损空单
                    hit = True
                    break
                elif hit_tp and hit_sl:
                    # 同根 K线高低点全打满，按收盘偏离倾向标记
                    labels[i] = 2 if close_vals[idx] >= entry_price else 0
                    hit = True
                    break

            if not hit:
                # 触达最大时长壁垒
                final_ret = (close_vals[i + max_bars] - entry_price) / entry_price
                if final_ret > tp_dyn * 0.45:
                    labels[i] = 2
                elif final_ret < -sl_dyn * 0.45:
                    labels[i] = 0
                else:
                    labels[i] = 1

        return pd.Series(labels, index=df.index)
