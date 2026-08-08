"""进程内服务单例与模型注册中心。

修复点：
- 模型 joblib 由单一注册中心管理：原子文件替换 + mtime 自动重载 + RLock 保护，
  再也不会出现「在线重训写文件时预测线程读到半个 pickle」
- fetcher / tuner / trader / predictor 全局各一份，构造副作用（建表）只做一次
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from src.models.base import BaseModel
from src.utils.logger import get_logger

log = get_logger("core.services")

MODEL_PATH = Path("models_saved/ensemble_btc_5m_model.joblib")


class ModelRegistry:
    """模型热插拔注册中心（线程安全）。"""

    def __init__(self, path: Path = MODEL_PATH):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._model: Optional[BaseModel] = None
        self._mtime: float = -1.0

    def get(self) -> Optional[BaseModel]:
        """返回缓存模型；文件被替换后自动重载。文件不存在/损坏返回 None。"""
        with self._lock:
            try:
                mtime = self.path.stat().st_mtime
            except OSError:
                return self._model  # 文件没有就用内存里的（可能为 None）
            if self._model is not None and mtime == self._mtime:
                return self._model
            try:
                model = BaseModel.load(self.path)
                self._model = model
                self._mtime = mtime
                log.info("model loaded from %s (mtime=%s)", self.path, mtime)
            except Exception as e:
                log.warning("model load failed (retrain in progress?): %s", e)
            return self._model

    def update(self, model: BaseModel) -> None:
        """训练完成后直接更新内存引用（磁盘由调用方原子保存）。"""
        with self._lock:
            self._model = model
            try:
                self._mtime = self.path.stat().st_mtime
            except OSError:
                self._mtime = -1.0

    def status(self) -> dict:
        with self._lock:
            exists = self.path.exists()
            return {
                "path": str(self.path),
                "exists": exists,
                "cached": self._model is not None,
                "weights": list(getattr(self._model, "weights", []) or []) if self._model is not None else [],
            }


_registry: Optional[ModelRegistry] = None
_fetcher = None
_oracle = None
_trader = None
_future_predictor = None
_tuner = None
_lock = threading.RLock()

# 特征构建互斥锁：future_predictor 的 feature_pipeline 是可变共享单例（内部 scaler 等状态）。
# market_loop 预测、API 的 engines/live/candles 端点都可能并发触发 build_dataset，
# 竞争会造成数据错位（曾导致训练阶段 NoneType 异常），统一持此锁串行化。
_feature_build_lock = threading.RLock()


def feature_build_lock() -> threading.RLock:
    return _feature_build_lock


def get_registry() -> ModelRegistry:
    global _registry
    with _lock:
        if _registry is None:
            _registry = ModelRegistry()
        return _registry


def get_fetcher():
    global _fetcher
    with _lock:
        if _fetcher is None:
            from src.data.live_fetcher import LiveCandleFetcher
            _fetcher = LiveCandleFetcher()
        return _fetcher


def get_oracle():
    global _oracle
    with _lock:
        if _oracle is None:
            from src.data.chainlink_fetcher import ChainlinkOracleFetcher
            _oracle = ChainlinkOracleFetcher(symbol="BTC/USD", db_path="okx_history/bars.db")
        return _oracle


def get_trader():
    global _trader
    with _lock:
        if _trader is None:
            from src.trading.okx_trader import OKXPaperTrader
            from src.utils.secrets_store import load_okx_credentials
            _trader = OKXPaperTrader(db_path="okx_history/bars.db")
            creds = load_okx_credentials()
            if any(creds.values()):
                _trader.update_credentials(creds["api_key"], creds["secret_key"], creds["passphrase"])
        return _trader


def get_tuner():
    global _tuner
    with _lock:
        if _tuner is None:
            from src.pipeline.online_tuner import OnlineSelfTuner
            _tuner = OnlineSelfTuner(db_path="okx_history/bars.db")
        return _tuner


_sentiment = None


def get_sentiment():
    global _sentiment
    with _lock:
        if _sentiment is None:
            from src.data.sentiment_fetcher import SentimentFetcher
            _sentiment = SentimentFetcher(db_path="okx_history/bars.db")
        return _sentiment


def get_future_predictor():
    global _future_predictor
    with _lock:
        if _future_predictor is None:
            from src.pipeline.future_predictor import FutureTrendPredictor
            _future_predictor = FutureTrendPredictor(tuner=get_tuner())
        return _future_predictor
