"""因子注册表（最小可用实现）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

REG_PATH = Path(__file__).resolve().parents[1] / "runtime_cache" / "factor_registry.json"


class FactorRegistry:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else REG_PATH
        self._items: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self._items = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self._items = []

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._items, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_all(self) -> List[Dict[str, Any]]:
        return list(self._items)

    def list_enabled(self) -> List[Dict[str, Any]]:
        return [x for x in self._items if x.get("enabled")]

    def summary(self) -> Dict[str, Any]:
        return {
            "total": len(self._items),
            "enabled": sum(1 for x in self._items if x.get("enabled")),
            "path": str(self.path),
        }


def eval_factor_on_df(item: Dict[str, Any], df: pd.DataFrame) -> Optional[float]:
    """对最后一根返回标量；无原子实现时返回 None。"""
    try:
        close = df["close"].astype(float)
        ret = close.pct_change()
        name = str(item.get("name", ""))
        if "mom" in name or "ret" in name:
            return float(ret.iloc[-5:].sum())
        if "rsi" in name:
            delta = close.diff()
            gain = delta.clip(lower=0).rolling(14, min_periods=5).mean()
            loss = (-delta.clip(upper=0)).rolling(14, min_periods=5).mean()
            rs = gain / loss.replace(0, np.nan)
            rsi = 100 - (100 / (1 + rs))
            return float((rsi.iloc[-1] - 50) / 50)
        return float(ret.iloc[-1]) if pd.notna(ret.iloc[-1]) else None
    except Exception:
        return None
