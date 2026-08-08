"""
6 分钟在线守护进程：同步 K 线 → 预言机 → 对账 → 可选重训 → 新预测落库
启动时自动 ensure_history 回填至 2019（后台可配置关闭）。
"""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd

from src.config import get_config
from src.data.live_fetcher import LiveCandleFetcher
from src.data.chainlink_fetcher import ChainlinkOracleFetcher
from src.pipeline.future_predictor import FutureTrendPredictor
from src.pipeline.online_tuner import OnlineSelfTuner
from src.utils.logger import get_logger

log = get_logger("pipeline.live_daemon")


class LiveDaemon:
    def __init__(
        self,
        config=None,
        db_path: str = "okx_history/bars.db",
        retrain_every_bars: int = 48,
        interval_seconds: int = 360,
        auto_backfill: bool = True,
    ):
        self.config = config or get_config()
        self.db_path = str(db_path)
        self.retrain_every_bars = retrain_every_bars
        self.interval_seconds = interval_seconds
        self.auto_backfill = auto_backfill
        self.fetcher = LiveCandleFetcher(
            save_path="data/raw/BTC-USDT-SWAP_5m.csv",
            db_path=self.db_path,
        )
        self.chainlink_fetcher = ChainlinkOracleFetcher(symbol="BTC/USD", db_path=self.db_path)
        self.future_predictor = FutureTrendPredictor()
        self.tuner = OnlineSelfTuner(db_path=self.db_path, config=self.config)
        self.last_update_time = None
        self.bars_since_retrain = 0
        self._history_ensured = False

    def ensure_history_once(self) -> int:
        """首次运行自动回填至 2019；已覆盖则跳过。"""
        if self._history_ensured or not self.auto_backfill:
            return 0
        log.info("auto ensure_history starting (target ≈ 2019-12-16)...")
        try:
            n = self.fetcher.ensure_history()
            self._history_ensured = True
            log.info("auto ensure_history finished new_rows=%s", n)
            return n
        except Exception as e:
            log.exception("auto ensure_history failed: %s", e)
            return 0

    def run_cycle_once(self) -> Dict[str, Any]:
        now_str = datetime.now().strftime("%H:%M:%S")
        log.info("--- cycle start %s ---", now_str)

        # 0. 首次自动历史回填（不阻塞后续逻辑过久时仍会写盘）
        self.ensure_history_once()

        # 1. 最新 5m
        df_latest = self.fetcher.update_and_merge_to_local()
        last_bar = df_latest.iloc[-1]
        latest_ts = int(pd.to_datetime(last_bar["timestamp"]).timestamp())
        latest_close = float(last_bar["close"])
        self.last_update_time = last_bar["timestamp"]
        self.bars_since_retrain += 1
        log.info("latest bar ts=%s close=%.2f n_rows=%s", self.last_update_time, latest_close, len(df_latest))

        # 2. 预言机
        try:
            self.chainlink_fetcher.sync_and_store(ref_ts=latest_ts, ref_price=latest_close)
        except Exception as e:
            log.warning("oracle sync: %s", e)

        # 3. 待结预测对账
        eval_res = self.tuner.evaluate_all_pending_predictions(df_history=df_latest)
        log.info("settled predictions: %s", eval_res.get("settled_count", 0))

        # 4. 条件重训
        if self.bars_since_retrain >= self.retrain_every_bars:
            log.info("retrain trigger bars_since=%s", self.bars_since_retrain)
            try:
                self.tuner.fine_tune_model(df_latest)
                self.bars_since_retrain = 0
            except Exception as e:
                log.warning("fine_tune skipped: %s", e)

        # 5. 新预测
        future_df = self.future_predictor.predict_future_candles(
            df_history=df_latest,
            n_future_bars=1,  # 固定单根预测
            auto_warmup=True,
        )
        if not future_df.empty:
            log.info(
                "future pred_dir=%s conf=%s n_bars=%s",
                future_df.iloc[0].get("pred_dir"),
                future_df.iloc[0].get("confidence"),
                len(future_df),
            )

        # 6. 落库
        self.tuner.log_predictions(future_df, pred_time=int(time.time()))

        log.info("--- cycle done ---")
        return {
            "status": "success",
            "last_time": self.last_update_time,
            "total_records": len(df_latest),
            "eval_result": eval_res,
            "future_candles": future_df,
        }

    def start_loop(self, interval_seconds: Optional[int] = None):
        interval = interval_seconds or self.interval_seconds
        log.info("LiveDaemon loop start interval=%ss auto_backfill=%s", interval, self.auto_backfill)
        while True:
            try:
                self.run_cycle_once()
                time.sleep(interval)
            except KeyboardInterrupt:
                log.info("LiveDaemon stopped by user")
                break
            except Exception as e:
                log.exception("cycle error, retry in 25s: %s", e)
                time.sleep(25)
