"""常用目录，读 config.yaml data 段。"""
from __future__ import annotations

from pathlib import Path


def processed_dir(config=None) -> Path:
    from src.config import get_config
    cfg = config or get_config()
    p = Path((cfg.get_section("data") or {}).get("processed_data_dir", "data/processed"))
    p.mkdir(parents=True, exist_ok=True)
    return p
