"""标签：下一根/多根 5m 方向（与交易 horizon 对齐，无未来函数进特征）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_targets(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    forward_periods=3 → 预测未来 3 根收盘相对当前的方向（默认与 UI 最少 3 根对齐）。
    标签列 target: 2=UP, 0=DOWN, 1=NEUTRAL

    5m BTC 典型波动约 5~20 bps。阈值过大→几乎全 NEUTRAL。默认 threshold=0.0008。
    """
    out = df.copy()
    k = int(cfg.get("forward_periods", 3))  # 默认预测未来 3 根 5m
    thresh = float(cfg.get("threshold", 0.0008))

    future = out["close"].shift(-k)
    ret = (future - out["close"]) / (out["close"] + 1e-12)
    out["target_return"] = ret

    labels = np.ones(len(out), dtype=int)
    labels[ret > thresh] = 2
    labels[ret < -thresh] = 0
    out["target"] = labels
    return out
