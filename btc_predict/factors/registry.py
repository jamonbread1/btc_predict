"""
因子库 registry：持久化因子定义、IC、启用状态。
默认路径：btc_predict/factors/data/registry.json
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("btc_predict.factors.registry")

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
            if abs(float(x.get("ic", 0))) < min_abs_ic and x.get("enabled"):
                x["enabled"] = False
                x["decayed"] = True
                n += 1
        if n:
            self.save()
        return n


def eval_factor_on_df(item: Dict[str, Any], df: pd.DataFrame) -> Optional[float]:
    """
    计算因子在 df 上最新值。
    支持 type=atom（直接取原子）或 type=expr（简单二元组合）。
    """
    from .atoms import compute_atom_matrix

    mat = compute_atom_matrix(df)
    ftype = item.get("type", "atom")

    if ftype == "atom":
        col = item.get("atom") or item.get("name")
        if col not in mat.columns:
            return None
        val = mat[col].iloc[-1]
        return float(val) if pd.notna(val) else None

    if ftype == "expr":
        # {"op": "sub"|"add"|"mul"|"div", "left": atom, "right": atom}
        op = item.get("op", "sub")
        left = item.get("left")
        right = item.get("right")
        if left not in mat.columns or right not in mat.columns:
            return None
        a = mat[left]
        b = mat[right]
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
        val = s.iloc[-1]
        return float(val) if pd.notna(val) else None

    return None
