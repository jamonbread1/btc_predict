"""核心服务层：设置持久化 / 后台任务 / 市场循环 / 信号引擎 / 服务单例。"""
from src.core.jobs import JobManager
from src.core.market_loop import MarketLoop
from src.core.settings import get_settings, get_value, update_settings
from src.core.signal_engine import SignalEngine

__all__ = [
    "JobManager",
    "MarketLoop",
    "SignalEngine",
    "get_settings",
    "get_value",
    "update_settings",
]
