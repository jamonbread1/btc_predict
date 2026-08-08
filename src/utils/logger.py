"""
统一日志模块
- 控制台 + 按日滚动本地文件 logs/btc_predict_YYYYMMDD.log
- 所有模块通过 get_logger(__name__) 获取
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Optional

_LOG_DIR = Path("logs")
_INITIALIZED = False
_ROOT_NAME = "btc_predict"


def _ensure_handlers(level: int = logging.DEBUG) -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return

    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(_ROOT_NAME)
    root.setLevel(level)
    root.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台：INFO+
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    root.addHandler(console)

    # 本地文件：DEBUG+，按日滚动，保留 14 天
    log_file = _LOG_DIR / f"btc_predict_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = TimedRotatingFileHandler(
        filename=str(log_file),
        when="midnight",
        interval=1,
        backupCount=14,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    # 独立 OKX 网络调试日志
    okx_path = _LOG_DIR / "okx_api.log"
    okx_handler = logging.FileHandler(okx_path, encoding="utf-8")
    okx_handler.setLevel(logging.DEBUG)
    okx_handler.setFormatter(fmt)
    okx_logger = logging.getLogger(f"{_ROOT_NAME}.okx")
    okx_logger.setLevel(logging.DEBUG)
    okx_logger.addHandler(okx_handler)
    okx_logger.propagate = True

    _INITIALIZED = True


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """返回子 logger，自动挂到 btc_predict 根下。"""
    _ensure_handlers()
    if not name:
        return logging.getLogger(_ROOT_NAME)
    if name.startswith(_ROOT_NAME):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT_NAME}.{name}")
