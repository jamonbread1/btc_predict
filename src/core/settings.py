"""用户设置本地持久化。

- 存于 config/user_settings.json（已 gitignore），进程内单例 + 文件锁-free。
- Web 端所有可调参数（预测根数、同步间隔、自动行情、交易门槛等）都经由这里
  读写；前端同时镜像到浏览器 localStorage，改动即时生效，无需整页刷新。
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict

SETTINGS_PATH = Path("config/user_settings.json")

DEFAULTS: Dict[str, Any] = {
    # 主盘
    "n_future_bars": 1,   # 固定单根预测（多步外推已弃用，该值不再开放调整）
    "auto_market_loop": True,       # 后台行情循环总开关
    "market_sync_seconds": 90,      # 完整同步周期（预言机/预测/落库）
    "fast_poll_seconds": 15,        # 高频轻量拉取（最新几根 K + 对账）
    "autonomous_trade": False,      # 模拟盘自动发单总闸
    # 在线迭代（默认手动：由 Web「迭代」按钮或 POST /api/jobs retrain 触发）
    "auto_retrain": False,
    "retrain_every_bars": 48,       # auto_retrain=True 时每 N 根新 K 线触发
    "use_1m_compose": False,        # True=完整周期内用 1m K 线合成近端 5m
    "show_dual_engines": True,      # 主盘显示双引擎预测卡片
    # 训练
    "train_model": "ensemble",
    "train_max_bars": 8000,
    "train_trials": 8,
    "train_tune": True,
    "train_source": "db",           # db | synth
    # 回测
    "bt_model": "lightgbm",
    "bt_max_bars": 30000,
    "bt_compound": False,
    "bt_synth": False,
    "bt_min_conf": 0.55,
}

_lock = threading.RLock()
_cache: Dict[str, Any] | None = None
_cache_mtime: float = 0.0


def _read_file() -> Dict[str, Any]:
    if not SETTINGS_PATH.exists():
        return {}
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_settings() -> Dict[str, Any]:
    """合并默认值与磁盘值，带 mtime 缓存（多线程安全）。"""
    global _cache, _cache_mtime
    with _lock:
        try:
            mtime = SETTINGS_PATH.stat().st_mtime if SETTINGS_PATH.exists() else 0.0
        except Exception:
            mtime = 0.0
        if _cache is None or mtime != _cache_mtime:
            merged = dict(DEFAULTS)
            merged.update(_read_file())
            _cache = merged
            _cache_mtime = mtime
        return dict(_cache)


def get_value(key: str, default: Any = None) -> Any:
    return get_settings().get(key, DEFAULTS.get(key, default))


def update_settings(patch: Dict[str, Any]) -> Dict[str, Any]:
    """原子写入：tmp 文件 + replace，避免并发读到半个 JSON。"""
    global _cache, _cache_mtime
    if not isinstance(patch, dict):
        return get_settings()
    with _lock:
        merged = dict(DEFAULTS)
        merged.update(_read_file())
        # 只允许已知 key，陌生 key 记录但不影响默认结构
        for k, v in patch.items():
            if k in DEFAULTS or isinstance(v, (int, float, str, bool)) or v is None:
                merged[k] = v
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = SETTINGS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(SETTINGS_PATH)
        _cache = merged
        try:
            _cache_mtime = SETTINGS_PATH.stat().st_mtime
        except Exception:
            _cache_mtime = time.time()
        return dict(merged)
