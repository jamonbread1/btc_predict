"""因子库验证：对已登记因子重算 IS/OOS Rank IC，更新启用状态。"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from .atoms import compute_atom_matrix
from .evaluate import calc_ic_stats, calc_oos_rank_ic, make_forward_label
from .registry import FactorRegistry, eval_factor_on_df
from .miner import FactorMiner

logger = logging.getLogger("factors.validate")


def _series_for_item(item: Dict[str, Any], mat: pd.DataFrame, df: pd.DataFrame) -> Optional[pd.Series]:
    ftype = item.get("type", "atom")
    transform = item.get("transform")
    if ftype == "atom":
        col = item.get("atom") or item.get("name")
        if col not in mat.columns and str(col).startswith("atom_"):
            col = str(col)[5:]
        if col not in mat.columns:
            return None
        s = mat[col]
        if transform == "rank60":
            return s.rolling(60, min_periods=20).rank(pct=True)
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
            return a / b.replace(0, pd.NA)
    return None


def validate_registry(
    df: Optional[pd.DataFrame] = None,
    min_abs_rank_ic: float = 0.02,
    min_oos_rank_ic: float = 0.01,
    candle_limit: int = 600,
) -> Dict[str, Any]:
    if df is None:
        df = FactorMiner(candle_limit=candle_limit).fetch_history()
    if df is None or len(df) < 120:
        return {"ok": False, "error": "history too short", "n": 0 if df is None else len(df)}

    mat = compute_atom_matrix(df)
    forward = make_forward_label(df["close"].astype(float), horizon=1)
    reg = FactorRegistry()
    items = reg.list_all()
    if not items:
        return {"ok": True, "validated": 0, "enabled": 0, "results": [], "message": "registry empty — 请先挖掘"}

    results = []
    now = datetime.now(timezone.utc).isoformat()
    for item in items:
        series = _series_for_item(item, mat, df)
        if series is None:
            item["enabled"] = False
            item["last_validated"] = now
            item["validate_error"] = "series_missing"
            reg.upsert(item)
            results.append({"name": item.get("name"), "enabled": False, "error": "series_missing"})
            continue
        stats = calc_ic_stats(series, forward)
        oos = calc_oos_rank_ic(series, forward, train_ratio=0.7)
        ric = float(stats.get("rank_ic") or 0)
        oos_ric = float(oos.get("oos_rank_ic") or 0)
        if ric != ric:
            ric = 0.0
        if oos_ric != oos_ric:
            oos_ric = 0.0
        same_sign = ric * oos_ric > 0 or abs(oos_ric) < 1e-6
        enabled = abs(ric) >= min_abs_rank_ic and abs(oos_ric) >= min_oos_rank_ic and same_sign
        item.update({
            "rank_ic": ric,
            "oos_rank_ic": oos_ric,
            "ic": float(stats.get("ic") or 0),
            "ir": float(stats.get("ir") or 0) if stats.get("ir") == stats.get("ir") else 0.0,
            "n": int(stats.get("n") or 0),
            "enabled": enabled,
            "last_validated": now,
            "weight": max(0.15, abs(oos_ric or ric) * 12),
        })
        reg.upsert(item)
        results.append({
            "name": item.get("name"),
            "rank_ic": round(ric, 4),
            "oos_rank_ic": round(oos_ric, 4),
            "enabled": enabled,
            "n": item.get("n"),
        })

    enabled_n = sum(1 for r in results if r.get("enabled"))
    logger.info("validate done total=%d enabled=%d", len(results), enabled_n)
    return {
        "ok": True,
        "validated": len(results),
        "enabled": enabled_n,
        "bars": len(df),
        "results": sorted(results, key=lambda x: abs(x.get("oos_rank_ic") or 0), reverse=True),
    }
