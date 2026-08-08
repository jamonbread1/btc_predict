"""后台行情循环（单拥有者线程）。

替代 Streamlit 时代「每次页面交互都同步行情 + JS 硬刷新」的模式：
- 线程独立按间隔运行：拉 K 线 → 预言机 → 待结预测对账 → （按间隔）在线重训 →
  新预测落库 → 自动发单（若开启）
- 手动同步复用同一把锁，与自动循环绝对不会并发写库
- 状态只读快照供 API 轮询；任何异常只记录不让线程退出
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

import pandas as pd

from src.core import services
from src.core.settings import get_settings
from src.utils.logger import get_logger

log = get_logger("core.market_loop")


class MarketLoop:
    _instance: Optional["MarketLoop"] = None
    _inst_lock = threading.Lock()

    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._cycle_lock = threading.Lock()      # 同一时刻只跑一轮（自动/手动共用）
        self._manual_trigger = threading.Event()
        self._bars_since_retrain = 0
        self._last_future_df: Optional[pd.DataFrame] = None
        self._last_history_tail: Optional[pd.DataFrame] = None
        self._state: Dict[str, Any] = {
            "loop_running": False,
            "last_sync_ts": 0.0,
            "last_bar_ts": None,
            "last_close": None,
            "n_bars": 0,
            "last_signal": None,
            "last_error": "",
            "cycles": 0,
            "predicting": False,
        }
        self._state_lock = threading.RLock()

    @classmethod
    def instance(cls) -> "MarketLoop":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = MarketLoop()
            return cls._instance

    # ------------------------------------------------------------- state I/O
    def _set_state(self, **kwargs) -> None:
        with self._state_lock:
            self._state.update(kwargs)

    def get_status(self) -> Dict[str, Any]:
        with self._state_lock:
            s = dict(self._state)
        settings = get_settings()
        s["auto_market_loop"] = bool(settings.get("auto_market_loop", True))
        s["market_sync_seconds"] = int(settings.get("market_sync_seconds", 90))
        s["autonomous_trade"] = bool(settings.get("autonomous_trade", False))
        s["model"] = services.get_registry().status()
        return s

    def get_last_future(self) -> Optional[pd.DataFrame]:
        with self._state_lock:
            return None if self._last_future_df is None else self._last_future_df.copy()

    def get_last_history_tail(self) -> Optional[pd.DataFrame]:
        with self._state_lock:
            return None if self._last_history_tail is None else self._last_history_tail.copy()

    # ------------------------------------------------------------- lifecycle
    def start(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="market-loop", daemon=True)
        self._thread.start()
        self._set_state(loop_running=True)
        log.info("market loop started")
        return True

    def stop(self) -> None:
        self._stop.set()
        self._manual_trigger.set()
        self._set_state(loop_running=False)
        log.info("market loop stop requested")

    def _loop(self) -> None:
        while not self._stop.is_set():
            settings = get_settings()
            interval = max(30, int(settings.get("market_sync_seconds", 90)))
            if settings.get("auto_market_loop", True):
                try:
                    self.run_cycle(trigger="auto")
                except Exception as e:
                    log.exception("market cycle failed: %s", e)
                    self._set_state(last_error=str(e))
            # 手动触发可打断 sleep
            self._manual_trigger.wait(timeout=interval)
            self._manual_trigger.clear()
        self._set_state(loop_running=False)

    def request_manual_sync(self) -> bool:
        """请求立即跑一轮（如果循环在跑则唤醒；否则同步执行由调用方的线程）。"""
        if self._thread is not None and self._thread.is_alive():
            self._manual_trigger.set()
            return True
        return False

    # ------------------------------------------------------------- the cycle
    def run_cycle(self, trigger: str = "manual") -> Dict[str, Any]:
        """完整一轮。带重入锁：并发调用直接返回 busy。"""
        if not self._cycle_lock.acquire(blocking=False):
            return {"status": "busy", "trigger": trigger}
        try:
            return self._run_cycle_inner(trigger)
        finally:
            self._cycle_lock.release()

    def _run_cycle_inner(self, trigger: str) -> Dict[str, Any]:
        settings = get_settings()
        t0 = time.time()
        fetcher = services.get_fetcher()
        tuner = services.get_tuner()

        df_latest = fetcher.update_and_merge_to_local()
        if df_latest is None or df_latest.empty:
            self._set_state(last_error="no market data", last_sync_ts=time.time())
            return {"status": "no_data"}

        last_bar = df_latest.iloc[-1]
        latest_close = float(last_bar["close"])
        latest_ts = int(pd.to_datetime(last_bar["timestamp"]).timestamp())
        self._bars_since_retrain += 1

        # 预言机（失败不影响主流程）
        try:
            services.get_oracle().sync_and_store(ref_ts=latest_ts, ref_price=latest_close)
        except Exception as e:
            log.warning("oracle sync skipped: %s", e)

        # 对账
        try:
            eval_res = tuner.evaluate_all_pending_predictions(df_latest, auto_retrain=False)
        except Exception as e:
            log.warning("settle predictions failed: %s", e)
            eval_res = {"settled_count": 0}

        # 条件重训（间隔由 settings 控制）
        retrain_every = max(6, int(settings.get("retrain_every_bars", 48)))
        if self._bars_since_retrain >= retrain_every:
            try:
                tuner.fine_tune_model(df_latest)
                self._bars_since_retrain = 0
            except Exception as e:
                log.warning("online fine_tune skipped: %s", e)

        # 预测
        self._set_state(predicting=True)
        future_df = pd.DataFrame()
        signal = None
        try:
            fp = services.get_future_predictor()
            future_df = fp.predict_future_candles(
                df_latest,
                n_future_bars=int(settings.get("n_future_bars", 6)),
                auto_warmup=True,
            )
            if future_df is not None and not future_df.empty:
                signal = {
                    "pred_dir": str(future_df.iloc[0].get("pred_dir", "NEUTRAL")),
                    "confidence": float(future_df.iloc[0].get("confidence", 0.0)),
                    "is_bull_trap": bool(future_df.iloc[0].get("is_bull_trap", False)),
                    "is_bear_trap": bool(future_df.iloc[0].get("is_bear_trap", False)),
                    "trap_reason": str(future_df.iloc[0].get("trap_reason", "")),
                }
                tuner.log_predictions(future_df, pred_time=int(time.time()))
        except Exception as e:
            log.warning("future prediction failed: %s", e)
        finally:
            self._set_state(predicting=False)

        with self._state_lock:
            self._last_future_df = future_df if future_df is not None else pd.DataFrame()
            self._last_history_tail = df_latest.tail(320).copy()
        self._set_state(
            last_sync_ts=time.time(),
            last_bar_ts=str(last_bar["timestamp"]),
            last_close=latest_close,
            n_bars=len(df_latest),
            last_signal=signal,
            last_error="",
            cycles=self._state.get("cycles", 0) + 1,
        )

        # 自动发单（设置打开且信号明确）
        trade_res: Dict[str, Any] = {}
        if settings.get("autonomous_trade", False) and signal and signal.get("pred_dir") in ("UP", "DOWN"):
            try:
                trader = services.get_trader()
                rv = float(df_latest["close"].pct_change().tail(12).std() or 0.002)
                import numpy as np
                trade_res = trader.execute_autonomous_step(
                    pred_dir=signal["pred_dir"],
                    last_close=latest_close,
                    avail_usdt=10000.0,
                    realized_vol=rv,
                    confidence=float(signal.get("confidence") or 55.0),
                    expected_move=float(np.clip(rv * 1.2, 0.0004, 0.004)),
                )
            except Exception as e:
                trade_res = {"status": "error", "msg": str(e)}

        return {
            "status": "ok",
            "trigger": trigger,
            "elapsed_s": round(time.time() - t0, 2),
            "latest_close": latest_close,
            "n_bars": len(df_latest),
            "settled": eval_res.get("settled_count", 0),
            "signal": signal,
            "trade": trade_res,
        }
