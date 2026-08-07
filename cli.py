#!/usr/bin/env python3
"""
BTC-USDT-SWAP 5分钟周期价格预测与量化回测系统 CLI (Command Line Interface)
支持数据准备、多周期量化特征工程、多模型训练与验证、永续合约策略回测、
在线全自动同步、向远古时间段深度抓取补齐及 Web UI 工作台启动。
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

# 确保能直接在根目录下调用
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.config import get_config
from src.pipeline.runner import PipelineRunner
from src.data.sample_generator import generate_synthetic_btc_data
from src.data.live_fetcher import LiveCandleFetcher
from src.pipeline.live_daemon import LiveDaemon
from src.models import BaseModel


def main():
    parser = argparse.ArgumentParser(
        description="🚀 BTC-USDT-SWAP 5分钟周期智能预测与策略系统 (经反诱多波浪与去中心化预言机对撞增强版)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
常用使用示例:
  1. (新增) 自动向更早年代分页补齐 OKX 历史 K线至数据库
     python cli.py backfill --timeframe 5m --pages 10
  
  2. 一站式训练与真实手续费策略回测 (默认使用 Multi-Model Adaptive Ensemble)
     python cli.py backtest --model ensemble
     python cli.py backtest --model lightgbm --file data/raw/BTC-USDT-SWAP_5m.csv
  
  3. 启动在线 24/7 实时数据拉取与 6分钟循环收合推优后台
     python cli.py live-daemon --interval 360
  
  4. 启动亮黑机构专版可视控制终端 (Streamlit Web Dashboard)
     python cli.py ui --port 8501
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="选用的子指令列表")

    # 1. generate-data
    p_gen = subparsers.add_parser("generate-data", help="生成带有动量趋势与肥尾波动率的测试 K线文件")
    p_gen.add_argument("--timeframe", type=str, default="5m", help="周期(默认5m)")
    p_gen.add_argument("--periods", type=int, default=50000, help="生成数据根数(默认50000)")
    p_gen.add_argument("--output", type=str, default="data/raw/BTC-USDT-SWAP_5m.csv", help="输出保存目录")

    # 2. train
    p_train = subparsers.add_parser("train", help="使用真实或备用行情训练防过拟合量化模型并自动验证")
    p_train.add_argument("--model", type=str, default="ensemble", choices=["lightgbm", "xgboost", "catboost", "lstm", "random_forest", "ensemble"], help="算法名称")
    p_train.add_argument("--file", type=str, default=None, help="指定要载入主训的 5m 行情路径(支持 CSV/Parquet)")
    p_train.add_argument("--config", type=str, default="config/config.yaml", help="配置文件相对路径")

    # 3. backtest
    p_bt = subparsers.add_parser("backtest", help="全周期一体化加载->特征生产->去共线性防过拟合训练->回测")
    p_bt.add_argument("--model", type=str, default="ensemble", choices=["lightgbm", "xgboost", "catboost", "lstm", "random_forest", "ensemble"], help="预测决策模型")
    p_bt.add_argument("--file", type=str, default=None, help="制定主训的 5m 行情文件(或让引擎自己匹配)")
    p_bt.add_argument("--config", type=str, default="config/config.yaml", help="配置文件 relative path")

    # 4. live-daemon
    p_daemon = subparsers.add_parser("live-daemon", help="全自动线上同步最新的 5分钟 K线并执行在线推算/重训")
    p_daemon.add_argument("--interval", type=int, default=360, help="轮询刷新的时间间隔秒数 (默认 360 秒/6分钟)")
    p_daemon.add_argument("--retrain-bars", type=int, default=48, help="积累新行情的根数阈值即可自动唤起后台重训练")

    # 5. backfill
    p_fill = subparsers.add_parser("backfill", help="使用 OKX 历史 K线深采接口 (/api/v5/market/history-candles) 往早前补足数据")
    p_fill.add_argument("--timeframe", type=str, default="5m", help="要补抓的 K线时间周期, 默认为 5m")
    p_fill.add_argument("--pages", type=int, default=10, help="往早期历史回退追抓的分页数 (每页100根K线)")

    # 6. ui / dashboard
    p_ui = subparsers.add_parser("ui", help="启动亮黑深色专业机构量化看盘终端 (Streamlit Web Dashboard)")
    p_ui.add_argument("--port", type=int, default=8501, help="面板启动侦听的端口号")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    if args.command == "generate-data":
        print(f"📦 正在生成 [{args.timeframe}] 周期的行情记录...")
        df = generate_synthetic_btc_data(timeframe=args.timeframe, n_periods=args.periods, output_path=args.output)
        print(f"✅ 生成成功! 数据文件已放置在: {args.output}")

    elif args.command == "train":
        config_mgr = get_config(args.config)
        runner = PipelineRunner(config_mgr)
        runner.load_and_preprocess(args.file)
        runner.train_model(args.model)

    elif args.command == "backtest":
        config_mgr = get_config(args.config)
        runner = PipelineRunner(config_mgr)
        runner.run_all(file_path=args.file, model_type=args.model)

    elif args.command == "live-daemon":
        daemon = LiveDaemon(retrain_every_bars=args.retrain_bars, interval_seconds=args.interval)
        daemon.start_loop(interval_seconds=args.interval)

    elif args.command == "backfill":
        print(f"📥 正在针对 [{args.timeframe}] 周期启动 OKX /history-candles 深度历史向早回溯抓取... (目标: {args.pages} 页)")
        fetcher = LiveCandleFetcher(timeframe=args.timeframe)
        cnt = fetcher.backfill_earlier_history_okx(max_pages=args.pages)
        print(f"🎉 成功追捕保存早年 K线: {cnt:,} 笔！")

    elif args.command == "ui":
        print(f"🌟 正在启动 Streamlit 交互式量化工作台 (监听 0.0.0.0:{args.port})...")
        cmd = [
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", str(args.port),
            "--server.address", "0.0.0.0",
            "--server.headless", "true"
        ]
        try:
            subprocess.run(cmd)
        except KeyboardInterrupt:
            print("\n👋 仪表盘被停止.")


if __name__ == "__main__":
    main()
