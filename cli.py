#!/usr/bin/env python3
"""
BTC-USDT-SWAP 5m 预测与量化系统 CLI
"""
import os
import sys
import argparse
import subprocess

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.config import get_config
from src.pipeline.runner import PipelineRunner
from src.data.sample_generator import generate_synthetic_btc_data
from src.data.live_fetcher import LiveCandleFetcher
from src.pipeline.live_daemon import LiveDaemon
from src.utils.logger import get_logger

log = get_logger("cli")


def main():
    parser = argparse.ArgumentParser(
        description="BTC-USDT-SWAP 5m ML prediction & paper trading",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py ensure-history          # auto backfill to 2019 (no page knobs)
  python cli.py live-daemon             # 6-min loop; auto history on first run
  python cli.py backtest --model ensemble
  python cli.py ui --port 8501
  python cli.py smoke                   # public OKX endpoint smoke test
  python cli.py evaluate --max-bars 8000 --trials 8   # tune + accuracy report
        """,
    )
    sub = parser.add_subparsers(dest="command")

    p_gen = sub.add_parser("generate-data", help="synthetic OHLCV for offline tests")
    p_gen.add_argument("--timeframe", default="5m")
    p_gen.add_argument("--periods", type=int, default=50000)
    p_gen.add_argument("--output", default="data/raw/BTC-USDT-SWAP_5m.csv")

    p_train = sub.add_parser("train")
    p_train.add_argument("--model", default="ensemble",
                         choices=["lightgbm", "xgboost", "catboost", "lstm", "random_forest", "ensemble"])
    p_train.add_argument("--file", default=None)
    p_train.add_argument("--config", default="config/config.yaml")

    p_bt = sub.add_parser("backtest")
    p_bt.add_argument("--model", default="ensemble",
                      choices=["lightgbm", "xgboost", "catboost", "lstm", "random_forest", "ensemble"])
    p_bt.add_argument("--file", default=None)
    p_bt.add_argument("--config", default="config/config.yaml")

    p_daemon = sub.add_parser("live-daemon", help="6-min online loop")
    p_daemon.add_argument("--interval", type=int, default=360)
    p_daemon.add_argument("--retrain-bars", type=int, default=48)
    p_daemon.add_argument("--no-backfill", action="store_true", help="skip auto history ensure")

    p_hist = sub.add_parser("ensure-history", help="auto pull history to 2019 (no manual paging)")
    p_hist.add_argument("--timeframe", default="5m")

    p_fill = sub.add_parser("backfill", help="legacy limited-page backfill")
    p_fill.add_argument("--timeframe", default="5m")
    p_fill.add_argument("--pages", type=int, default=5)

    p_ui = sub.add_parser("ui")
    p_ui.add_argument("--port", type=int, default=8501)

    p_smoke = sub.add_parser("smoke", help="smoke-test OKX public APIs")

    p_eval = sub.add_parser("evaluate", help="train on history, tune sub-models, report val/test accuracy")
    p_eval.add_argument("--model", default="ensemble",
                        choices=["lightgbm", "xgboost", "catboost", "ensemble"])
    p_eval.add_argument("--file", default=None, help="CSV/Parquet path; default load from DB/config")
    p_eval.add_argument("--max-bars", type=int, default=None, help="use only last N bars for a local dry-run")
    p_eval.add_argument("--trials", type=int, default=None, help="Optuna trials per sub-model (default from config)")
    p_eval.add_argument("--no-tune", action="store_true", help="skip hyperparameter search")
    p_eval.add_argument("--config", default="config/config.yaml")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    if args.command == "generate-data":
        generate_synthetic_btc_data(timeframe=args.timeframe, n_periods=args.periods, output_path=args.output)
        log.info("synthetic data written to %s", args.output)

    elif args.command == "train":
        runner = PipelineRunner(get_config(args.config))
        runner.load_and_preprocess(args.file)
        runner.train_model(args.model)

    elif args.command == "backtest":
        runner = PipelineRunner(get_config(args.config))
        runner.run_all(file_path=args.file, model_type=args.model)

    elif args.command == "live-daemon":
        daemon = LiveDaemon(
            retrain_every_bars=args.retrain_bars,
            interval_seconds=args.interval,
            auto_backfill=not args.no_backfill,
        )
        daemon.start_loop(interval_seconds=args.interval)

    elif args.command == "ensure-history":
        fetcher = LiveCandleFetcher(timeframe=args.timeframe)
        n = fetcher.ensure_history()
        log.info("ensure-history complete new_rows=%s", n)

    elif args.command == "backfill":
        fetcher = LiveCandleFetcher(timeframe=args.timeframe)
        n = fetcher.backfill_earlier_history_okx(max_pages=args.pages)
        log.info("backfill pages=%s inserted=%s", args.pages, n)

    elif args.command == "ui":
        log.info("starting Streamlit on port %s", args.port)
        cmd = [
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", str(args.port),
            "--server.address", "0.0.0.0",
            "--server.headless", "true",
        ]
        try:
            subprocess.run(cmd)
        except KeyboardInterrupt:
            log.info("UI stopped")

    elif args.command == "evaluate":
        from src.pipeline.evaluator import TrainValidateEvaluator
        ev = TrainValidateEvaluator(get_config(args.config))
        ev.run(
            file_path=args.file,
            model_type=args.model,
            max_bars=args.max_bars,
            tune=not args.no_tune,
            n_trials=args.trials,
        )

    elif args.command == "smoke":
        _run_smoke()


def _run_smoke():
    import requests
    from datetime import datetime, timezone

    headers = {"User-Agent": "btc-predict-smoke/1.0"}
    base = "https://www.okx.com"
    checks = []

    def check(name, path, params):
        try:
            r = requests.get(f"{base}{path}", params=params, headers=headers, timeout=8)
            j = r.json()
            ok = r.status_code == 200 and j.get("code") == "0"
            n = len(j.get("data") or [])
            checks.append((name, ok, f"HTTP {r.status_code} code={j.get('code')} n={n}"))
            log.info("[smoke] %s -> %s %s", name, "PASS" if ok else "FAIL", checks[-1][2])
            return j
        except Exception as e:
            checks.append((name, False, str(e)))
            log.error("[smoke] %s FAIL %s", name, e)
            return None

    check("candles", "/api/v5/market/candles", {"instId": "BTC-USDT-SWAP", "bar": "5m", "limit": "5"})
    j = check("history-candles", "/api/v5/market/history-candles", {"instId": "BTC-USDT-SWAP", "bar": "5m", "limit": "5"})
    check("instruments", "/api/v5/public/instruments", {"instType": "SWAP", "instId": "BTC-USDT-SWAP"})

    after = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    j2 = check(
        "history-candles@2020",
        "/api/v5/market/history-candles",
        {"instId": "BTC-USDT-SWAP", "bar": "5m", "limit": "3", "after": str(after)},
    )
    if j2 and j2.get("data"):
        ts = int(j2["data"][0][0])
        log.info("[smoke] sample history ts=%s", datetime.utcfromtimestamp(ts / 1000))

    passed = sum(1 for _, ok, _ in checks if ok)
    log.info("[smoke] summary %s/%s passed", passed, len(checks))
    for name, ok, detail in checks:
        print(f"  {'✓' if ok else '✗'} {name}: {detail}")


if __name__ == "__main__":
    main()
