"""标签：下一根 5m 方向（与交易 horizon 对齐，无未来函数进特征）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_targets(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    forward_periods=1 → 预测下一根收盘相对当前收盘的方向。
    标签列 target: 2=UP, 0=DOWN, 1=NEUTRAL

    注意：5m BTC 典型波动约 5~20 bps。阈值过大（如 0.6%）会导致几乎全是 NEUTRAL，
    模型会学成「永远中性」。默认 threshold=0.0008（8 bps）。
    """
    out = df.copy()
    k = int(cfg.get("forward_periods", 1))
    thresh = float(cfg.get("threshold", 0.0008))

    future = out["close"].shift(-k)
    ret = (future - out["close"]) / (out["close"] + 1e-12)
    out["target_return"] = ret

    labels = np.ones(len(out), dtype=int)
    labels[ret > thresh] = 2
    labels[ret < -thresh] = 0
    out["target"] = labels
    return out
