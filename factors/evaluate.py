"""因子评估：IC / Rank IC / 多折 OOS / 稳定性（IS 与 OOS 之间留 gap）。"""

from __future__ import annotations

from typing import Dict, List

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


def calc_ic_stats(factor: pd.Series, forward_ret: pd.Series, rolling: int = 60) -> Dict[str, float]:
    s = pd.DataFrame({"f": factor, "y": forward_ret}).dropna()
    if len(s) < rolling + 10:
        ic = calc_ic(factor, forward_ret)
        ric = calc_rank_ic(factor, forward_ret)
        return {"ic": ic, "rank_ic": ric, "ic_mean": ic, "ic_std": float("nan"), "ir": float("nan"), "n": len(s)}

    ics = []
    step = max(1, rolling // 4)
    for i in range(rolling, len(s), step):
        w = s.iloc[i - rolling : i]
        c = w["f"].corr(w["y"], method="spearman")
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
    gap: int = 5,
) -> Dict[str, float]:
    """IS/OOS Rank IC，中间留 gap 根，降低标签重叠泄露。"""
    s = pd.DataFrame({"f": factor, "y": forward_ret}).dropna()
    n = len(s)
    if n < 80:
        return {"oos_rank_ic": float("nan"), "is_rank_ic": float("nan"), "n_oos": 0, "stability": 0.0}

    cut = int(n * train_ratio)
    gap = max(0, min(gap, max(0, (n - cut) // 4)))
    is_part = s.iloc[: max(0, cut - gap)]
    oos_part = s.iloc[cut:]
    is_ric = float(is_part["f"].corr(is_part["y"], method="spearman")) if len(is_part) >= 30 else float("nan")
    oos_ric = float(oos_part["f"].corr(oos_part["y"], method="spearman")) if len(oos_part) >= 25 else float("nan")

    # 多段靠后 OOS，段间也留小 gap
    folds = []
    for a, b in ((0.55, 0.72), (0.70, 0.88), (0.80, 1.0)):
        lo, hi = int(n * a), int(n * b)
        if hi - lo < 25:
            continue
        part = s.iloc[lo:hi]
        c = float(part["f"].corr(part["y"], method="spearman"))
        if c == c:
            folds.append(c)
    fold_mean = float(np.mean(folds)) if folds else oos_ric
    fold_std = float(np.std(folds)) if len(folds) >= 2 else 0.0

    stability = 0.0
    if is_ric == is_ric and oos_ric == oos_ric and abs(is_ric) > 1e-9:
        ratio = min(abs(oos_ric), abs(is_ric)) / max(abs(oos_ric), abs(is_ric))
        same = 1.0 if is_ric * oos_ric > 0 else 0.0
        fold_agree = 0.0
        if folds:
            signs = [np.sign(x) for x in folds if abs(x) > 1e-9]
            if signs:
                fold_agree = abs(sum(signs)) / len(signs)
        stability = float(np.clip(0.45 * ratio + 0.30 * same + 0.25 * fold_agree, 0.0, 1.0))

    return {
        "oos_rank_ic": oos_ric,
        "is_rank_ic": is_ric,
        "oos_fold_mean": fold_mean if fold_mean == fold_mean else 0.0,
        "oos_fold_std": fold_std,
        "stability": stability,
        "n_oos": len(oos_part),
        "n_is": len(is_part),
        "gap": gap,
    }


def quality_score(
    rank_ic: float,
    oos_rank_ic: float,
    is_rank_ic: float,
    stability: float,
    ir: float = 0.0,
) -> float:
    """保守综合分：惩罚 OOS 虚高、不稳定。"""
    if rank_ic != rank_ic:
        return 0.0
    oos = oos_rank_ic if oos_rank_ic == oos_rank_ic else 0.0
    is_r = is_rank_ic if is_rank_ic == is_rank_ic else rank_ic
    robust = min(abs(oos), abs(is_r), abs(rank_ic))
    if oos * is_r < 0:
        return 0.0
    st = stability if stability == stability else 0.0
    ir_term = 0.0
    if ir == ir:
        ir_term = float(np.clip(abs(ir) / 3.0, 0.0, 0.25))
    return float(robust * (0.55 + 0.45 * st) + ir_term * robust)


def make_forward_label(close: pd.Series, horizon: int = 1) -> pd.Series:
    return close.pct_change(horizon).shift(-horizon)


def corr_filter(series_map: Dict[str, pd.Series], ranked_names: list, max_corr: float = 0.75) -> list:
    kept, kept_series = [], []
    for name in ranked_names:
        s = series_map.get(name)
        if s is None:
            continue
        ok = True
        for ks in kept_series:
            pair = pd.DataFrame({"a": s, "b": ks}).dropna()
            if len(pair) < 40:
                continue
            c = abs(float(pair["a"].corr(pair["b"])))
            if c == c and c > max_corr:
                ok = False
                break
        if ok:
            kept.append(name)
            kept_series.append(s)
    return kept
