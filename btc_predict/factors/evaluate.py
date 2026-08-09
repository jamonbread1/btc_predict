"""因子评估：IC / Rank IC / 简易分组收益。"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def calc_ic(factor: pd.Series, forward_ret: pd.Series) -> float:
    """Pearson IC。"""
    s = pd.DataFrame({"f": factor, "y": forward_ret}).dropna()
    if len(s) < 30:
        return float("nan")
    return float(s["f"].corr(s["y"], method="pearson"))


def calc_rank_ic(factor: pd.Series, forward_ret: pd.Series) -> float:
    """Spearman Rank IC。"""
    s = pd.DataFrame({"f": factor, "y": forward_ret}).dropna()
    if len(s) < 30:
        return float("nan")
    return float(s["f"].corr(s["y"], method="spearman"))


def calc_ic_stats(
    factor: pd.Series,
    forward_ret: pd.Series,
    rolling: int = 60,
) -> Dict[str, float]:
    """IC 均值、标准差、IR（信息比率）。"""
    s = pd.DataFrame({"f": factor, "y": forward_ret}).dropna()
    if len(s) < rolling + 10:
        ic = calc_ic(factor, forward_ret)
        ric = calc_rank_ic(factor, forward_ret)
        return {
            "ic": ic,
            "rank_ic": ric,
            "ic_mean": ic,
            "ic_std": float("nan"),
            "ir": float("nan"),
            "n": len(s),
        }

    ics = []
    for i in range(rolling, len(s)):
        w = s.iloc[i - rolling : i]
        c = w["f"].corr(w["y"])
        if c == c:
            ics.append(c)
    ics_arr = np.array(ics) if ics else np.array([np.nan])
    ic_mean = float(np.nanmean(ics_arr))
    ic_std = float(np.nanstd(ics_arr))
    ir = ic_mean / ic_std if ic_std and ic_std > 1e-12 else float("nan")
    return {
        "ic": calc_ic(factor, forward_ret),
        "rank_ic": calc_rank_ic(factor, forward_ret),
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "ir": ir,
        "n": len(s),
    }


def make_forward_label(close: pd.Series, horizon: int = 1) -> pd.Series:
    """下一根（或 horizon 根后）收益率，作回归标签；方向可用 sign。"""
    return close.pct_change(horizon).shift(-horizon)
