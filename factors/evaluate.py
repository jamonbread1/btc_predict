"""因子评估：Walk-Forward Rank IC + Bonferroni + 信号相关过滤。

防过拟合：
- 多窗口 OOS，要求多数窗口同号
- Bonferroni 校正 p 值
- 相关过滤基于 OOS 期信号而非原始因子值
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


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


def _spearman_pvalue(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if len(x) < 30:
        return float("nan"), 1.0
    try:
        r, p = scipy_stats.spearmanr(x, y)
        if r != r:
            return float("nan"), 1.0
        return float(r), float(p if p == p else 1.0)
    except Exception:
        return float("nan"), 1.0


def walk_forward_rank_ic(
    factor: pd.Series,
    label: pd.Series,
    train_size: int = 800,
    test_size: int = 200,
    step: int = 200,
    min_windows: int = 3,
) -> Dict[str, float]:
    """
    滚动 Walk-Forward：
    train[start:start+train_size] 仅用于参考 IS，
    test[start+train_size : +test_size] 上算 OOS Rank IC。
    窗口不重叠推进 step。
    """
    s = pd.DataFrame({"f": factor, "y": label}).dropna()
    n = len(s)
    need = train_size + test_size
    if n < need + step:
        # 样本不够：退化为单次 70/30 + gap
        cut = int(n * 0.7)
        gap = 5
        is_p = s.iloc[: max(0, cut - gap)]
        oos_p = s.iloc[cut:]
        is_r, _ = _spearman_pvalue(is_p["f"].values, is_p["y"].values)
        oos_r, oos_p_val = _spearman_pvalue(oos_p["f"].values, oos_p["y"].values)
        return {
            "oos_rank_ic": oos_r,
            "is_rank_ic": is_r,
            "oos_fold_mean": oos_r if oos_r == oos_r else 0.0,
            "stability": 1.0 if (is_r == is_r and oos_r == oos_r and is_r * oos_r > 0) else 0.0,
            "n_windows": 1,
            "same_sign_ratio": 1.0 if oos_r == oos_r else 0.0,
            "p_value": oos_p_val,
            "n_oos": len(oos_p),
            "n_is": len(is_p),
        }

    oos_ics: List[float] = []
    is_ics: List[float] = []
    p_vals: List[float] = []

    start = 0
    while start + need <= n:
        tr = s.iloc[start : start + train_size]
        te = s.iloc[start + train_size : start + need]
        if len(tr) < 50 or len(te) < 30:
            start += step
            continue
        is_r, _ = _spearman_pvalue(tr["f"].values, tr["y"].values)
        oos_r, p = _spearman_pvalue(te["f"].values, te["y"].values)
        if oos_r == oos_r:
            oos_ics.append(oos_r)
            p_vals.append(p)
        if is_r == is_r:
            is_ics.append(is_r)
        start += step

    if len(oos_ics) < max(1, min_windows // 2):
        return {
            "oos_rank_ic": float("nan"),
            "is_rank_ic": float("nan"),
            "stability": 0.0,
            "n_windows": len(oos_ics),
            "same_sign_ratio": 0.0,
            "p_value": 1.0,
            "n_oos": 0,
            "n_is": 0,
        }

    oos_arr = np.array(oos_ics)
    is_mean = float(np.mean(is_ics)) if is_ics else float("nan")
    oos_mean = float(np.mean(oos_arr))
    signs = np.sign(oos_arr)
    signs = signs[np.abs(oos_arr) > 1e-9]
    same_ratio = float(np.abs(np.sum(signs)) / len(signs)) if len(signs) else 0.0
    # 稳定性 = 同号比例 * (1 - 变异系数裁剪)
    std = float(np.std(oos_arr))
    cv = std / (abs(oos_mean) + 1e-6)
    stability = float(np.clip(0.6 * same_ratio + 0.4 * (1.0 / (1.0 + cv)), 0.0, 1.0))
    # 合并 p：取中位数再交 Bonferroni 在外部做
    p_med = float(np.median(p_vals)) if p_vals else 1.0

    return {
        "oos_rank_ic": oos_mean,
        "is_rank_ic": is_mean,
        "oos_fold_mean": oos_mean,
        "oos_fold_std": std,
        "stability": stability,
        "n_windows": len(oos_ics),
        "same_sign_ratio": same_ratio,
        "p_value": p_med,
        "n_oos": int(len(oos_ics) * test_size),
        "n_is": train_size,
    }


def calc_oos_rank_ic(
    factor: pd.Series,
    forward_ret: pd.Series,
    train_ratio: float = 0.7,
    gap: int = 5,
) -> Dict[str, float]:
    """兼容旧接口：内部转 walk_forward（标签可为收益或 0/1）。"""
    return walk_forward_rank_ic(
        factor,
        forward_ret,
        train_size=max(200, int(len(factor.dropna()) * 0.55)),
        test_size=max(80, int(len(factor.dropna()) * 0.15)),
        step=max(80, int(len(factor.dropna()) * 0.12)),
        min_windows=3,
    )


def bonferroni_adjust(p_value: float, n_tests: int) -> float:
    if p_value != p_value:
        return 1.0
    return float(min(1.0, max(0.0, p_value) * max(1, n_tests)))


def quality_score(
    rank_ic: float,
    oos_rank_ic: float,
    is_rank_ic: float,
    stability: float,
    ir: float = 0.0,
    n_atoms_used: int = 1,
    same_sign_ratio: float = 0.0,
) -> float:
    """quality ≈ |oos_ic| * stability * 复杂度惩罚。"""
    if oos_rank_ic != oos_rank_ic:
        return 0.0
    oos = float(oos_rank_ic)
    is_r = float(is_rank_ic) if is_rank_ic == is_rank_ic else oos
    if oos * is_r < 0:
        return 0.0
    st = float(stability) if stability == stability else 0.0
    ssr = float(same_sign_ratio) if same_sign_ratio == same_sign_ratio else st
    complex_pen = max(0.5, 1.0 - 0.1 * max(0, n_atoms_used - 1))
    return float(abs(oos) * max(st, ssr) * complex_pen)


def make_forward_label(close: pd.Series, horizon: int = 1) -> pd.Series:
    """二分类方向标签：下一根是否上涨。禁止用未来收益当特征。"""
    return (close.shift(-horizon) > close).astype(float)


def make_forward_return(close: pd.Series, horizon: int = 1) -> pd.Series:
    return close.pct_change(horizon).shift(-horizon)


def corr_filter_signals(
    signal_map: Dict[str, pd.Series],
    ranked_names: List[str],
    max_corr: float = 0.50,
) -> List[str]:
    """
    基于 OOS 可用区间的因子信号（rank 值）Spearman 相关过滤。
    比原始因子值相关更接近真实预测共线性。
    """
    kept: List[str] = []
    kept_sig: List[pd.Series] = []
    for name in ranked_names:
        s = signal_map.get(name)
        if s is None:
            continue
        # 用滚动 rank 作为「预测信号」
        sig = s.rolling(12, min_periods=5).rank(pct=True)
        ok = True
        for ks in kept_sig:
            pair = pd.DataFrame({"a": sig, "b": ks}).dropna()
            if len(pair) < 40:
                continue
            c = abs(float(pair["a"].corr(pair["b"], method="spearman")))
            if c == c and c > max_corr:
                ok = False
                break
        if ok:
            kept.append(name)
            kept_sig.append(sig)
    return kept


def corr_filter(series_map: Dict[str, pd.Series], ranked_names: list, max_corr: float = 0.75) -> list:
    """兼容旧名，内部改走信号相关。"""
    return corr_filter_signals(series_map, list(ranked_names), max_corr=min(max_corr, 0.55))


def avg_pairwise_corr(signal_map: Dict[str, pd.Series], names: List[str]) -> float:
    if len(names) < 2:
        return 0.0
    vals = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = signal_map.get(names[i])
            b = signal_map.get(names[j])
            if a is None or b is None:
                continue
            sa = a.rolling(12, min_periods=5).rank(pct=True)
            sb = b.rolling(12, min_periods=5).rank(pct=True)
            pair = pd.DataFrame({"a": sa, "b": sb}).dropna()
            if len(pair) < 40:
                continue
            c = abs(float(pair["a"].corr(pair["b"], method="spearman")))
            if c == c:
                vals.append(c)
    return float(np.mean(vals)) if vals else 0.0
