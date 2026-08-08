"""标签：下一根 5m 方向（与交易 horizon 对齐，无未来函数进特征）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_targets(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    out = df.copy()
    k = int(cfg.get("forward_periods", 1))
    thresh = float(cfg.get("threshold", 0.0015))

    future = out["close"].shift(-k)
    ret = (future - out["close"]) / (out["close"] + 1e-12)
    out["target_return"] = ret

    tb = cfg.get("triple_barrier") or {}
    if tb.get("enabled", False):
        tp = float(tb.get("take_profit", 0.006))
        sl = float(tb.get("stop_loss", 0.003))
        labels = np.ones(len(out), dtype=int)
        labels[ret > max(tp, thresh)] = 2
        labels[ret < -max(sl, thresh)] = 0
        out["target"] = labels
    else:
        labels = np.ones(len(out), dtype=int)
        labels[ret > thresh] = 2
        labels[ret < -thresh] = 0
        out["target"] = labels

    return out
