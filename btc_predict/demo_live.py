"""
Quick live demo: fetch OKX data (fixed) -> single-bar prediction -> print.

Run:
    python -m btc_predict.demo_live
"""

from __future__ import annotations

import logging
import time

from btc_predict.data import LiveFetcher
from btc_predict.predict import SingleBarPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("btc_predict.demo")


def main(loop: bool = True, interval_sec: float = 15.0) -> None:
    fetcher = LiveFetcher(inst_id="BTC-USDT", swap_inst_id="BTC-USDT-SWAP")
    predictor = SingleBarPredictor(bar="1m", lookback=90, z_window=30)

    while True:
        try:
            snap = fetcher.fetch(candle_limit=120, include_taker=True)
            pred = predictor.predict(snap.candles_1m)

            print("=" * 60)
            print(f"[{pred.ts.strftime('%Y-%m-%d %H:%M:%S')} UTC]  next 1m bar")
            print(f"  direction     : {pred.direction}")
            print(f"  P(UP) / P(DOWN): {pred.prob_up:.3f} / {pred.prob_down:.3f}")
            print(f"  confidence    : {pred.confidence:.3f}")
            print(f"  signal_strength: {pred.signal_strength:+.3f}")
            print(f"  expected_acc  : {pred.expected_accuracy}")
            if pred.meta:
                print(f"  meta          : {pred.meta}")
            print(f"  candles rows  : {len(snap.candles_1m)}")
            if snap.taker_volume is not None:
                print(f"  taker_volume  : got {len(snap.taker_volume)} rows (OK)")
            else:
                print("  taker_volume  : None (skipped or failed)")
            print("=" * 60)

        except Exception as e:
            logger.exception("Demo loop error: %s", e)

        if not loop:
            break
        time.sleep(interval_sec)


if __name__ == "__main__":
    main(loop=True, interval_sec=15.0)
