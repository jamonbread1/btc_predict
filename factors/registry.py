"""
因子库 registry：持久化因子定义、IC、启用状态。
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("factors.registry")

DEFAULT_PATH = Path(__file__).parent / "data" / "registry.json"


class FactorRegistry:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else DEFAULT_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._items: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._items = data.get("factors", [])
            except Exception as e:
                logger.warning("load registry failed: %s", e)
                self._items = []
        else:
            self._items = []

    def save(self) -> None:
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "factors": self._items,
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_all(self) -> List[Dict[str, Any]]:
        return list(self._items)

    def list_enabled(self) -> List[Dict[str, Any]]:
        return [x for x in self._items if x.get("enabled", False)]

    def summary(self) -> Dict[str, Any]:
        all_f = self._items
        en = self.list_enabled()
        updated = None
        if self.path.exists():
            try:
                updated = json.loads(self.path.read_text(encoding="utf-8")).get("updated_at")
            except Exception:
                pass
        return {
            "total": len(all_f),
            "enabled": len(en),
            "path": str(self.path),
            "updated_at": updated,
            "top": sorted(
                en,
                key=lambda x: abs(x.get("oos_rank_ic") or x.get("rank_ic") or 0),
                reverse=True,
            )[:8],
        }

    def upsert(self, factor: Dict[str, Any]) -> None:
        name = factor["name"]
        for i, x in enumerate(self._items):
            if x.get("name") == name:
                self._items[i] = {**x, **factor}
                self.save()
                return
        self._items.append(factor)
        self.save()

    def set_enabled(self, name: str, enabled: bool) -> None:
        for x in self._items:
            if x.get("name") == name:
                x["enabled"] = enabled
                self.save()
                return

    def disable_decayed(self, min_abs_ic: float = 0.02) -> int:
        n = 0
        for x in self._items:
            score = abs(float(x.get("oos_rank_ic") or x.get("rank_ic") or 0))
            if score < min_abs_ic and x.get("enabled"):
                x["enabled"] = False
                x["decayed"] = True
                n += 1
        if n:
            self.save()
        return n


def _rolling_rank_last(s: pd.Series, window: int = 60) -> pd.Series:
    return s.rolling(window, min_periods=max(20, window // 3)).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1],
        raw=False,
    )


def _apply_transform(s: pd.Series, transform: Optional[str]) -> pd.Series:
    if transform == "rank60":
        return _rolling_rank_last(s)
    if transform == "delay3":
        return s.shift(3)
    return s


def eval_factor_series(item: Dict[str, Any], df: pd.DataFrame) -> Optional[pd.Series]:
    """返回整列因子序列（供滚动 z-score）。"""
    from .atoms import compute_atom_matrix

    mat = compute_atom_matrix(df)
    ftype = item.get("type", "atom")
    transform = item.get("transform")

    if ftype == "atom":
        col = item.get("atom") or item.get("name")
        if col not in mat.columns and str(col).startswith("atom_"):
            col = str(col)[5:]
        if not col or col not in mat.columns:
            return None
        return _apply_transform(mat[col], transform)

    if ftype == "expr":
        op = item.get("op", "sub")
        left = item.get("left")
        right = item.get("right")
        if left not in mat.columns or right not in mat.columns:
            return None
        a, b = mat[left], mat[right]
        if op == "sub":
            s = a - b
        elif op == "add":
            s = a + b
        elif op == "mul":
            s = a * b
        elif op == "div":
            s = a / b.replace(0, np.nan)
        else:
            return None
        return _apply_transform(s, transform)

    return None


def eval_factor_on_df(item: Dict[str, Any], df: pd.DataFrame) -> Optional[float]:
    series = eval_factor_series(item, df)
    if series is None or series.empty:
        return None
    val = series.iloc[-1]
    return float(val) if pd.notna(val) else None
