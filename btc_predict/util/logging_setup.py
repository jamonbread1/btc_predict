"""统一日志：控制台 + 滚动文件。"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

LOG_DIR = Path(__file__).resolve().parents[1] / "runtime_logs"
_initialized = False


def setup_logging(
    level: int = logging.INFO,
    log_dir: Optional[Path] = None,
    name: str = "btc_predict",
) -> None:
    global _initialized
    if _initialized:
        return

    log_dir = Path(log_dir) if log_dir else LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(level)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 避免重复 handler
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler) for h in root.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)

    log_file = log_dir / f"{name}.log"
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        fh = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        fh.setFormatter(fmt)
        root.addHandler(fh)

    # 预测审计日志（单独文件）
    audit = logging.getLogger("btc_predict.audit")
    audit.setLevel(logging.INFO)
    audit.propagate = False
    audit_path = log_dir / "predictions.log"
    if not audit.handlers:
        ah = RotatingFileHandler(
            audit_path,
            maxBytes=5 * 1024 * 1024,
            backupCount=8,
            encoding="utf-8",
        )
        ah.setFormatter(fmt)
        audit.addHandler(ah)

    _initialized = True
    logging.getLogger("btc_predict.util.logging_setup").info(
        "logging ready dir=%s", log_dir
    )
