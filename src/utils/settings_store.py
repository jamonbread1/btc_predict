"""本地参数持久化（JSON）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

SETTINGS_PATH = Path("data/local_settings/ui_settings.json")

DEFAULTS: Dict[str, Any] = {
    "signal": {
        "min_confidence": 0.50,
        "cost_buffer": 1.25,
        "tp_pct": 0.006,
        "sl_pct": 0.003,
        "limit_offset": 0.0002,
    },
    "backtest": {
        "initial_capital": 10000.0,
        "maker_fee_rate": 0.0002,
        "slippage_rate": 0.0002,
        "leverage": 2.0,
        "max_bars": 5000,
        "position_pct": 0.10,
    },
    "train": {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 5,
        "num_leaves": 24,
        "min_child_samples": 60,
        "train_ratio": 0.70,
        "val_ratio": 0.15,
        "model_name": "lightgbm_v2",
        "note": "",
    },
    "live": {
        "bars_limit": 180,
        "refresh_sec": 60,
        "active_model": None,
    },
}


def load_settings() -> Dict[str, Any]:
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SETTINGS_PATH.exists():
        save_settings(DEFAULTS)
        return json.loads(json.dumps(DEFAULTS))
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in data.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def save_settings(data: Dict[str, Any]) -> Dict[str, Any]:
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    current = {}
    if SETTINGS_PATH.exists():
        try:
            current = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            current = {}
    for k, v in data.items():
        if isinstance(v, dict) and isinstance(current.get(k), dict):
            current[k].update(v)
        else:
            current[k] = v
    merged = json.loads(json.dumps(DEFAULTS))
    for k, v in current.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k].update(v)
        else:
            merged[k] = v
    SETTINGS_PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    return merged
