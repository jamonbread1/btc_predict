"""因子库验证：与 FactorMiner 同一套 Walk-Forward / Bonferroni / 稳定性 / 信号相关过滤。

只复用已注册因子定义，不重新挖掘候选。
验证通过后写回 registry（enabled / weight / stability / p_adj 等）。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .atoms import compute_atom_matrix
from .evaluate import (
    avg_pairwise_corr,
    corr_filter_signals,
    make_forward_label,
)
from .miner import FactorMiner
from .registry import FactorRegistry

logger = logging.getLogger("factors.validate")


def _series_for_item(item: Dict[str, Any], mat: pd.DataFrame) -> Optional[pd.Series]:
    """与 Miner 候选构造同构：rank12 / delay1 / expr sub|add|mul|div。"""
    ftype = item.get("type", "atom")
    transform = item.get("transform")

    if ftype in ("atom", "live_pm"):
        col = item.get("atom") or item.get("name")
        if col not in mat.columns and str(col).startswith("atom_"):
            col = str(col)[5:]
        if col not in mat.columns and str(col).startswith("live_"):
            col = str(col)[5:]
        if col not in mat.columns and str(col).startswith("rank_"):
            # 名称即 rank_xxx 时尝试 atom
            base = str(col)[5:]
            if base in mat.columns:
                return mat[base].rolling(12, min_periods=5).rank(pct=True)
        if col not in mat.columns and str(col).startswith("delay1_"):
            base = str(col)[7:]
            if base in mat.columns:
                return mat[base].shift(1)
        if not col or col not in mat.columns:
            return None
        s = mat[col]
        if transform in ("rank12", "rank60"):
            # rank60 兼容旧项，统一按 Miner rank12 窗口重算更一致时可改 12
            w = 12 if transform == "rank12" else 12
            return s.rolling(w, min_periods=5).rank(pct=True)
        if transform == "delay1":
            return s.shift(1)
        if transform == "delay3":
            return s.shift(3)
        return s

    if ftype == "expr":
        left, right, op = item.get("left"), item.get("right"), item.get("op", "sub")
        if left not in mat.columns or right not in mat.columns:
            return None
        a, b = mat[left], mat[right]
        if op == "sub":
            return a - b
        if op == "add":
            return a + b
        if op == "mul":
            return a * b
        if op == "div":
            return a / b.replace(0, np.nan)
    return None


def validate_registry(
    df: Optional[pd.DataFrame] = None,
    min_abs_rank_ic: float = 0.025,
    min_oos_rank_ic: float = 0.015,
    candle_limit: int = 8000,
    min_stability: float = 0.50,
    max_corr: float = 0.50,
) -> Dict[str, Any]:
    candle_limit = max(2000, int(candle_limit))

    if df is None:
        df = FactorMiner(candle_limit=candle_limit).fetch_history()
    if df is None or len(df) < 2000:
        return {
            "ok": False,
            "error": f"history too short need>=2000 got={0 if df is None else len(df)}",
            "n": 0 if df is None else len(df),
        }

    if "vol" not in df.columns and "volume" in df.columns:
        df = df.copy()
        df["vol"] = df["volume"]

    # 与 Miner 一致：只用前 mine_ratio 做评估，尾部留给模型 holdout 概念隔离
    miner = FactorMiner(
        min_abs_rank_ic=min_abs_rank_ic,
        min_oos_rank_ic=min_oos_rank_ic,
        min_stability=min_stability,
        max_factors=20,
        candle_limit=len(df),
        max_corr=max_corr,
        mine_ratio=0.75,
        use_polymarket=False,
    )

    n_full = len(df)
    cut = max(200, int(n_full * miner.mine_ratio))
    cut = min(cut, n_full - 50) if n_full > 300 else n_full
    df_eval = df.iloc[:cut].copy()
    logger.info("validate bars=%d/%d ratio=%.2f", len(df_eval), n_full, len(df_eval) / max(n_full, 1))

    mat = compute_atom_matrix(df_eval)
    label = make_forward_label(df_eval["close"].astype(float), horizon=1)

    reg = FactorRegistry()
    items = reg.list_all()
    if not items:
        return {
            "ok": True,
            "validated": 0,
            "enabled": 0,
            "results": [],
            "message": "registry empty — 请先挖掘",
        }

    # live_pm 无历史序列，单独宽松处理
    evaluated: List[Dict[str, Any]] = []
    series_for_corr: Dict[str, pd.Series] = {}
    n_tests = max(1, len(items))

    for item in items:
        name = item.get("name") or "?"
        meta = {
            "type": item.get("type", "atom"),
            "atom": item.get("atom"),
            "transform": item.get("transform"),
            "op": item.get("op"),
            "left": item.get("left"),
            "right": item.get("right"),
            "n_atoms": int(item.get("n_atoms") or 1),
            "live_only": bool(item.get("live_only") or item.get("type") == "live_pm"),
        }
        series = _series_for_item(item, mat)
        if series is None:
            out = {
                **item,
                "enabled": False,
                "validated": True,
                "validate_error": "series_missing",
                "rank_ic": 0.0,
                "oos_rank_ic": 0.0,
                "stability": 0.0,
                "p_adj": 1.0,
                "quality": 0.0,
                "weight": 0.2,
            }
            evaluated.append(out)
            logger.info("validate skip %s series_missing", name)
            continue

        r = miner._eval_one(series, label, name, meta, n_tests=n_tests, n_bars=len(df_eval))
        if r is None:
            out = {
                **item,
                **meta,
                "enabled": False,
                "validated": True,
                "validate_error": "eval_failed",
                "rank_ic": 0.0,
                "oos_rank_ic": 0.0,
                "stability": 0.0,
                "p_adj": 1.0,
                "quality": 0.0,
                "weight": 0.2,
            }
            evaluated.append(out)
            continue

        merged = {**item, **r, **meta}
        merged["validated"] = True
        merged["validate_error"] = None
        evaluated.append(merged)
        if not meta.get("live_only"):
            series_for_corr[name] = series
        logger.info(
            "validate cand %s oos=%+.4f st=%.2f ssr=%.2f p_adj=%.3f q=%.4f",
            str(name)[:36],
            r.get("oos_rank_ic", 0),
            r.get("stability", 0),
            r.get("same_sign_ratio", 0),
            r.get("p_adj", 1),
            r.get("quality", 0),
        )

    # 启用门槛（与 Miner 相同）
    for c in evaluated:
        if c.get("validate_error"):
            c["enabled"] = False
            c["weight"] = miner._make_weight(c)
            continue
        c["enabled"] = miner._should_enable(c, n_tests=n_tests)
        c["weight"] = miner._make_weight(c)

    # 信号相关过滤：仅在通过门槛的非 live 因子上
    ranked = sorted(
        [c for c in evaluated if c.get("enabled") and not c.get("live_only")],
        key=lambda x: (x.get("quality", 0), abs(x.get("oos_rank_ic", 0))),
        reverse=True,
    )
    ranked_names = [c["name"] for c in ranked if c.get("name") in series_for_corr]
    kept_names = corr_filter_signals(series_for_corr, ranked_names, max_corr=max_corr)

    final_names: List[str] = []
    for nm in kept_names:
        trial = final_names + [nm]
        if avg_pairwise_corr(series_for_corr, trial) > 0.25 and len(trial) > 1:
            continue
        final_names.append(nm)
        if len(final_names) >= miner.max_factors:
            break
    kept_set = set(final_names)

    for c in evaluated:
        if c.get("live_only"):
            # live 保持 enabled 由 miner 规则；不参与相关过滤淘汰
            pass
        elif c.get("enabled") and c.get("name") not in kept_set:
            c["enabled"] = False
            c["validate_error"] = c.get("validate_error") or "corr_filtered"

    now = datetime.now(timezone.utc).isoformat()
    results = []
    for c in evaluated:
        c["last_validated"] = now
        c["mine_bars"] = len(df_eval)
        c["full_bars"] = n_full
        c["bar"] = "5m"
        reg.upsert(c)
        results.append({
            "name": c.get("name"),
            "rank_ic": round(float(c.get("rank_ic") or 0), 4),
            "oos_rank_ic": round(float(c.get("oos_rank_ic") or 0), 4),
            "stability": round(float(c.get("stability") or 0), 3),
            "same_sign_ratio": round(float(c.get("same_sign_ratio") or 0), 3),
            "p_adj": round(float(c.get("p_adj") or 1), 4),
            "quality": round(float(c.get("quality") or 0), 4),
            "weight": round(float(c.get("weight") or 0), 3),
            "enabled": bool(c.get("enabled")),
            "error": c.get("validate_error"),
        })

    enabled_n = sum(1 for r in results if r.get("enabled"))
    logger.info(
        "validate done total=%d enabled=%d bars=%d n_tests=%d",
        len(results), enabled_n, len(df_eval), n_tests,
    )
    return {
        "ok": True,
        "validated": len(results),
        "enabled": enabled_n,
        "bars": len(df_eval),
        "full_bars": n_full,
        "mine_ratio": miner.mine_ratio,
        "min_stability": min_stability,
        "max_corr": max_corr,
        "results": sorted(results, key=lambda x: abs(x.get("oos_rank_ic") or 0), reverse=True),
    }
