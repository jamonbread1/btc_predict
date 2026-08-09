"""
因子库 registry：持久化因子定义、IC、启用状态。
兼容路径：factors/data/registry.json 与 runtime_cache/factor_registry.json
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

_ROOT = Path(__file__).resolve().parents[1]
PRIMARY_PATH = Path(__file__).parent / "data" / "registry.json"
MIRROR_PATH = _ROOT / "runtime_cache" / "factor_registry.json"
CANDIDATE_PATHS = [
    PRIMARY_PATH,
    MIRROR_PATH,
    Path("factors/data/registry.json"),
    Path("runtime_cache/factor_registry.json"),
    Path("runtime_cache/registry.json"),
]


def _pick_existing_path() -> Path:
    best: Optional[Path] = None
    best_n = -1
    for p in CANDIDATE_PATHS:
        try:
            if p.exists() and p.stat().st_size > 10:
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    n = len(data.get("factors") or [])
                except Exception:
                    n = 0
                if n > best_n:
                    best_n = n
                    best = p
        except Exception:
            continue
    return best if best is not None else PRIMARY_PATH


class FactorRegistry:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else _pick_existing_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._items: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._items = data.get("factors", [])
                logger.info("registry loaded path=%s n=%d", self.path, len(self._items))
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
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(text, encoding="utf-8")
        try:
            MIRROR_PATH.parent.mkdir(parents=True, exist_ok=True)
            if self.path.resolve() != MIRROR_PATH.resolve():
                MIRROR_PATH.write_text(text, encoding="utf-8")
        except Exception as e:
            logger.debug("mirror registry failed: %s", e)
        try:
            if self.path.resolve() != PRIMARY_PATH.resolve():
                PRIMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
                PRIMARY_PATH.write_text(text, encoding="utf-8")
        except Exception:
            pass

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
            if score < min_abs_ic and x.get("enabled") and not x.get("live_only"):
                x["enabled"] = False
                x["decayed"] = True
                n += 1
        if n:
            self.save()
        return n


def _rolling_rank_last(s: pd.Series, window: int = 12) -> pd.Series:
    return s.rolling(window, min_periods=max(5, window // 3)).rank(pct=True)


def _apply_transform(s: pd.Series, transform: Optional[str]) -> pd.Series:
    if transform in ("rank60",):
        return _rolling_rank_last(s, 60)
    if transform in ("rank12", "rank60".replace("60", "12")):
        return _rolling_rank_last(s, 12)
    if transform == "rank12":
        return _rolling_rank_last(s, 12)
    if transform == "delay3":
        return s.shift(3)
    if transform == "delay1":
        return s.shift(1)
    return s


def eval_factor_series(item: Dict[str, Any], df: pd.DataFrame) -> Optional[pd.Series]:
    from .atoms import compute_atom_matrix

    mat = compute_atom_matrix(df)
    ftype = item.get("type", "atom")
    transform = item.get("transform")

    if ftype in ("atom", "live_pm"):
        col = item.get("atom") or item.get("name")
        if col not in mat.columns and str(col).startswith("atom_"):
            col = str(col)[5:]
        if col not in mat.columns and str(col).startswith("live_"):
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
