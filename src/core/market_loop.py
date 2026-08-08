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
        self._cycle_lock = threading.Lock()      # 同一时刻只跑一轮完整周期
        self._manual_trigger = threading.Event()
        self._bars_since_retrain = 0
        self._last_full_sync = 0.0
        self._last_future_df: Optional[pd.DataFrame] = None
        self._last_history_tail: Optional[pd.DataFrame] = None
        self._state: Dict[str, Any] = {
            "loop_running": False,
            "last_sync_ts": 0.0,      # 最近一次轻量拉取
            "last_full_sync_ts": 0.0, # 最近一次完整周期
            "last_bar_ts": None,
            "last_close": None,
            "n_bars": 0,
            "last_signal": None,
            "last_error": "",
            "cycles": 0,
            "fast_ticks": 0,
            "predicting": False,
            "last_retrain_ts": 0.0,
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
        s["fast_poll_seconds"] = int(settings.get("fast_poll_seconds", 15))
        s["autonomous_trade"] = bool(settings.get("autonomous_trade", False))
        s["auto_retrain"] = bool(settings.get("auto_retrain", False))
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
        """双频循环：fast tick（轻量拉最新几根+对账）按 fast_poll_seconds 跑；
        完整周期（预言机/预测/落库）按 market_sync_seconds 跑。"""
        while not self._stop.is_set():
            settings = get_settings()
            if settings.get("auto_market_loop", True):
                fast = max(5, int(settings.get("fast_poll_seconds", 15)))
                full = max(fast * 2, int(settings.get("market_sync_seconds", 90)))
                now = time.time()
                if now - self._last_full_sync >= full:
                    self._last_full_sync = now
                    try:
                        self.run_cycle(trigger="auto")
                    except Exception as e:
                        log.exception("market cycle failed: %s", e)
                        self._set_state(last_error=str(e))
                else:
                    try:
                        self._fast_tick()
                    except Exception as e:
                        log.warning("fast tick failed: %s", e)
                sleep_s = fast
            else:
                sleep_s = 5.0
            self._manual_trigger.wait(timeout=sleep_s)
            self._manual_trigger.clear()
        self._set_state(loop_running=False)

    def _fast_tick(self) -> Dict[str, Any]:
        """轻量高频：只拉最新 10 根 K 线写库 + 结算到期预测 + 刷状态。
        不做预言机/预测/重训（那是完整周期的事）。与完整周期共用重入锁。"""
        if not self._cycle_lock.acquire(blocking=False):
            return {"status": "busy"}
        try:
            fetcher = services.get_fetcher()
            df = fetcher.fetch_latest_okx_candles(limit=10)
            if df is not None and not df.empty:
                fetcher._store_dataframe_to_db(df)
            # 读取最新近端视图做对账
            df_tail = fetcher.update_and_merge_to_local(tail_limit=1500)
            settled = 0
            if df_tail is not None and not df_tail.empty:
                try:
                    res = services.get_tuner().evaluate_all_pending_predictions(df_tail, auto_retrain=False)
                    settled = int(res.get("settled_count", 0))
                except Exception as e:
                    log.warning("fast settle failed: %s", e)
                last_bar = df_tail.iloc[-1]
                with self._state_lock:
                    self._last_history_tail = df_tail.tail(320).copy()
                self._set_state(
                    last_sync_ts=time.time(),
                    last_bar_ts=str(last_bar["timestamp"]),
                    last_close=float(last_bar["close"]),
                    n_bars=len(df_tail),
                    fast_ticks=self._state.get("fast_ticks", 0) + 1,
                )
            return {"status": "ok", "settled": settled}
        finally:
            self._cycle_lock.release()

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

        # 可选：先用 1m K 线合成近端 5m（settings 开关，默认关）
        if settings.get("use_1m_compose", False):
            try:
                fetcher.compose_5m_from_1m(pages=2)
            except Exception as e:
                log.warning("1m compose skipped: %s", e)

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

        # 衍生品指标快照（OI/资金费率/多空比/主动买卖比 → 因子引擎数据源）
        try:
            fetcher.sync_derivatives()
        except Exception as e:
            log.warning("derivatives sync skipped: %s", e)

        # 情绪快照（F&G + RSS 新闻情绪，内部节流 30min，因子引擎数据源）
        try:
            services.get_sentiment().sync()
        except Exception as e:
            log.warning("sentiment sync skipped: %s", e)

        # 对账
        try:
            eval_res = tuner.evaluate_all_pending_predictions(df_latest, auto_retrain=False)
        except Exception as e:
            log.warning("settle predictions failed: %s", e)
            eval_res = {"settled_count": 0}

        # 在线重训：默认关闭，设置里打开后按间隔触发；手动迭代走 retrain 任务按钮
        retrain_every = max(6, int(settings.get("retrain_every_bars", 48)))
        if settings.get("auto_retrain", False) and self._bars_since_retrain >= retrain_every:
            try:
                tuner.fine_tune_model(df_latest)
                self._bars_since_retrain = 0
                self._set_state(last_retrain_ts=time.time())
            except Exception as e:
                log.warning("online fine_tune skipped: %s", e)

        # 预测
        self._set_state(predicting=True)
        future_df = pd.DataFrame()
        signal = None
        try:
            fp = services.get_future_predictor()
            with services.feature_build_lock():
                future_df = fp.predict_future_candles(
                    df_latest,
                    n_future_bars=1,  # 固定单根预测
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
            last_full_sync_ts=time.time(),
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
                    avail_usdt=None,  # 读 config paper_trading.avail_usdt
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
