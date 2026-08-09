"""因子评估：IC / Rank IC / 滚动 IR / 样本外切分。"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def calc_ic(factor: pd.Series, forward_ret: pd.Series) -> float:
    s = pd.DataFrame({"f": factor, "y": forward_ret}).dropna()
    if len(s) < 30:
        return float("nan")
    return float(s["f"].corr(s["y"], method="pearson"))


def calc_rank_ic(factor: pd.Series, forward_ret: pd.Series) -> float:
    s = pd.DataFrame({"f": factor, "y": forward_ret}).dropna()
    if len(s) < 30:
        return float("nan")
    return float(s["f"].corr(s["y"], method="spearman"))


def calc_ic_stats(
    factor: pd.Series,
    forward_ret: pd.Series,
    rolling: int = 60,
) -> Dict[str, float]:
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


def calc_oos_rank_ic(
    factor: pd.Series,
    forward_ret: pd.Series,
    train_ratio: float = 0.7,
) -> Dict[str, float]:
    """
    简单时间切分：前 train_ratio 训练段只用于参考，后段算 OOS Rank IC。
    因子本身是点特征，不拟合参数，OOS 即后段相关性，用于防过拟合筛选。
    """
    s = pd.DataFrame({"f": factor, "y": forward_ret}).dropna()
    n = len(s)
    if n < 60:
        return {"oos_rank_ic": float("nan"), "is_rank_ic": float("nan"), "n_oos": 0}

    cut = int(n * train_ratio)
    is_part = s.iloc[:cut]
    oos_part = s.iloc[cut:]
    is_ric = float(is_part["f"].corr(is_part["y"], method="spearman")) if len(is_part) >= 20 else float("nan")
    oos_ric = (
        float(oos_part["f"].corr(oos_part["y"], method="spearman"))
        if len(oos_part) >= 20
        else float("nan")
    )
    return {
        "oos_rank_ic": oos_ric,
        "is_rank_ic": is_ric,
        "n_oos": len(oos_part),
        "n_is": len(is_part),
    }


def make_forward_label(close: pd.Series, horizon: int = 1) -> pd.Series:
    return close.pct_change(horizon).shift(-horizon)


def corr_filter(
    series_map: Dict[str, pd.Series],
    ranked_names: list,
    max_corr: float = 0.85,
) -> list:
    """按已排序名字贪心去相关，保留多样性。"""
    kept = []
    kept_series = []
    for name in ranked_names:
        s = series_map.get(name)
        if s is None:
            continue
        ok = True
        for ks in kept_series:
            pair = pd.DataFrame({"a": s, "b": ks}).dropna()
            if len(pair) < 30:
                continue
            c = abs(float(pair["a"].corr(pair["b"])))
            if c == c and c > max_corr:
                ok = False
                break
        if ok:
            kept.append(name)
            kept_series.append(s)
    return kept
