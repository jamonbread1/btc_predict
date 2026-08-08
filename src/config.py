"""YAML 配置加载。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT = _ROOT / "config" / "config.yaml"
_cfg: Optional["ConfigManager"] = None


class ConfigManager:
    def __init__(self, path: Optional[Path] = None):
        p = Path(path) if path else _DEFAULT
        with open(p, "r", encoding="utf-8") as f:
            self._data: Dict[str, Any] = yaml.safe_load(f) or {}
        self.path = p

    def get_section(self, name: str) -> Dict[str, Any]:
        sec = self._data.get(name, {})
        return dict(sec) if isinstance(sec, dict) else {}

    def get(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self._data
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur


def get_config(path: Optional[Path] = None) -> ConfigManager:
    global _cfg
    if path is not None:
        return ConfigManager(path)
    if _cfg is None:
        _cfg = ConfigManager()
    return _cfg
