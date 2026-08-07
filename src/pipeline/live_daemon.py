import time
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

from src.config import get_config
from src.data.live_fetcher import LiveCandleFetcher
from src.data.chainlink_fetcher import ChainlinkOracleFetcher
from src.pipeline.future_predictor import FutureTrendPredictor
from src.pipeline.online_tuner import OnlineSelfTuner
from src.models import BaseModel


class LiveDaemon:
    """
    6 分钟实时在线同步、预言机对齐、实盘收盘比对与滚动自适应微调守护器 (6-Min Live Daemon & Self-Tuner)
    1. 默认设置每 6 分钟 (360 秒) 抓取闭合新 5m K线与 Chainlink 预言机现价，落入 okx_history/bars.db
    2. 对上一时间步推导的未来点位作实收对标 (Directional Accuracy & Residual Audit)
    3. 在野自适应调整多模型动态权重与在线建树
    4. 持续生成并记录最新 AI 推导线进入对付检查表 prediction_history
    """

    def __init__(
        self,
        config=None,
        db_path: str = "okx_history/bars.db",
        retrain_every_bars: int = 48,
        interval_seconds: int = 360
    ):
        self.config = config or get_config()
        self.db_path = str(db_path)
        self.retrain_every_bars = retrain_every_bars
        self.interval_seconds = interval_seconds
        self.fetcher = LiveCandleFetcher(save_path="data/raw/BTC-USDT-SWAP_5m.csv")
        self.chainlink_fetcher = ChainlinkOracleFetcher(symbol="BTC/USD", db_path=self.db_path)
        self.future_predictor = FutureTrendPredictor()
        self.tuner = OnlineSelfTuner(db_path=self.db_path, config=self.config)
        self.last_update_time = None
        self.bars_since_retrain = 0

    def run_cycle_once(self) -> Dict[str, Any]:
        """
        执行一次标准的 6 分钟闭环单步推断、预言机同步、实际偏差检测与自适应调参
        """
        now_str = datetime.now().strftime("%H:%M:%S")
        print(f"\n🔄 [{now_str}] --- 启动 6 分钟全量在线同步与校准备用循环 ---")

        # 1. 抓取与同步最新 5m K线主行情
        df_latest = self.fetcher.update_and_merge_to_local()
        last_bar = df_latest.iloc[-1]
        latest_ts = int(pd.to_datetime(last_bar["timestamp"]).timestamp())
        latest_close = float(last_bar["close"])
        self.last_update_time = last_bar["timestamp"]
        self.bars_since_retrain += 1

        # 2. 抓取与对准 Chainlink BTC/USD 去中心化预言机中位数
        try:
            self.chainlink_fetcher.sync_and_store(ref_ts=latest_ts, ref_price=latest_close)
        except Exception as e:
            print(f"⚠️ 同步预言机稍晚出现异常 ({e})")

        # 3. 对上一时刻的 AI 预测进行收盘对标与实际残差评对
        eval_res = self.tuner.evaluate_new_bar_and_tune(
            latest_ts=latest_ts,
            latest_close=latest_close,
            df_history=df_latest
        )

        # 4. 如果新增数据累计达到门槛或用户要求强制重构，调用在线回归建模
        if self.bars_since_retrain >= self.retrain_every_bars:
            print(f"🧠 [LiveDaemon] 新线规模到达设定的定长触发器 ({self.bars_since_retrain} >= {self.retrain_every_bars})，开启深度微调...")
            try:
                self.tuner.fine_tune_model(df_latest)
                self.bars_since_retrain = 0
            except Exception as e:
                print(f"⚠️ 增量自优异常: {e}")

        # 5. 结合新合成的 Chainlink 预言机基差与最新动量生成最新一轮推算
        future_df = self.future_predictor.predict_future_candles(
            df_history=df_latest,
            n_future_bars=6,
            auto_warmup=True
        )

        # 6. 将最新推算存进 prediction_history 数据库等待下一个 6分钟实战对比
        self.tuner.log_predictions(future_df, pred_time=int(time.time()))

        print(f"✅ [{datetime.now().strftime('%H:%M:%S')}] 6 分钟对对闭合成功 | Chainlink 去中心化定值在列 | 预测对错记录完成")

        return {
            "status": "success",
            "last_time": self.last_update_time,
            "total_records": len(df_latest),
            "eval_result": eval_res,
            "future_candles": future_df
        }

    def start_loop(self, interval_seconds: Optional[int] = None):
        """
        持续按设定的 6分钟周期不断轮询
        """
        interval = interval_seconds or self.interval_seconds
        print(f"🌐 [LiveDaemon] 6 分钟全自动守护进程启动! 每次循环间隔: {interval} 秒 ({interval//60} 分钟)")
        print(f"   • 同步表结构: okx_history/bars.db (meta, ohlcv, funding, chainlink_prices, prediction_history)")
        print(f"   • 自动比对机制: 实时核对上一时刻预测与当下真实收盘，对 Ensemble 进行反比对数损失动态微调")
        
        while True:
            try:
                self.run_cycle_once()
                time.sleep(interval)
            except KeyboardInterrupt:
                print("\n👋 [LiveDaemon] 收到用户终止，已安全结束 6 分钟轮询循环。")
                break
            except Exception as e:
                print(f"⚠️ [LiveDaemon] 轮询期间捕获异常: {e}，25 秒后尝试恢复循环...")
                time.sleep(25)
