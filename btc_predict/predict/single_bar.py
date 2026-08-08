"""
Single next-bar direction predictor with dynamic probability.

Design goals:
- Only predict the *next single* K-line (no multi-bar path that locks direction).
- Output direction + probability + confidence, refreshable every few seconds.
- Simple statistical engine as baseline; ready for factor / LGBM later.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("btc_predict.predict.single_bar")


@dataclass
class PredictionResult:
    ts: datetime
    bar: str
    direction: str  # "UP" | "DOWN" | "NEUTRAL"
    prob_up: float
    prob_down: float
    confidence: float
    signal_strength: float
    expected_accuracy: Optional[float] = None
    meta: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ts": self.ts.isoformat(),
            "bar": self.bar,
            "direction": self.direction,
            "prob_up": round(self.prob_up, 4),
            "prob_down": round(self.prob_down, 4),
            "confidence": round(self.confidence, 4),
            "signal_strength": round(self.signal_strength, 4),
            "expected_accuracy": self.expected_accuracy,
            "meta": self.meta or {},
        }


def _safe_returns(close: pd.Series, periods: int = 1) -> pd.Series:
    return close.pct_change(periods).replace([np.inf, -np.inf], np.nan)


class SingleBarPredictor:
    """
    Lightweight single-bar predictor.

    Current engine: statistical (return z-score + short momentum + volatility regime).
    Later: swap / ensemble with LGBM factor model without changing the public API.
    """

    def __init__(
        self,
        bar: str = "1m",
        lookback: int = 60,
        z_window: int = 30,
        neutral_threshold: float = 0.12,
    ) -> None:
        self.bar = bar
        self.lookback = lookback
        self.z_window = z_window
        self.neutral_threshold = neutral_threshold

    def predict(self, candles: pd.DataFrame) -> PredictionResult:
        """Predict direction of the *next* bar only."""
        now = datetime.now(timezone.utc)

        if candles is None or len(candles) < max(20, self.z_window // 2):
            return PredictionResult(
                ts=now,
                bar=self.bar,
                direction="NEUTRAL",
                prob_up=0.5,
                prob_down=0.5,
                confidence=0.0,
                signal_strength=0.0,
                meta={"reason": "insufficient_data", "n": len(candles) if candles is not None else 0},
            )

        df = candles.tail(self.lookback).copy()
        close = df["close"].astype(float)
        ret = _safe_returns(close, 1).dropna()

        if len(ret) < 10:
            return PredictionResult(
                ts=now,
                bar=self.bar,
                direction="NEUTRAL",
                prob_up=0.5,
                prob_down=0.5,
                confidence=0.0,
                signal_strength=0.0,
                meta={"reason": "insufficient_returns"},
            )

        window = min(self.z_window, len(ret))
        mu = ret.iloc[-window:].mean()
        sigma = ret.iloc[-window:].std(ddof=1) or 1e-8
        last_ret = ret.iloc[-1]
        z = (last_ret - mu) / sigma

        mom = ret.iloc[-5:].sum() if len(ret) >= 5 else ret.iloc[-3:].sum()

        vol = ret.iloc[-window:].std()
        vol_med = ret.std() or 1e-8
        vol_ratio = float(vol / vol_med)

        raw_score = (
            0.55 * np.tanh(z)
            + 0.35 * np.tanh(mom / (sigma * 3))
            - 0.10 * np.tanh(vol_ratio - 1.0)
        )
        raw_score = float(np.clip(raw_score, -1.0, 1.0))

        prob_up = 1.0 / (1.0 + np.exp(-2.2 * raw_score))
        prob_up = float(np.clip(prob_up, 0.05, 0.95))
        prob_down = 1.0 - prob_up

        edge = abs(prob_up - 0.5)
        if edge < self.neutral_threshold:
            direction = "NEUTRAL"
            confidence = edge / self.neutral_threshold * 0.4
        else:
            direction = "UP" if prob_up > 0.5 else "DOWN"
            confidence = min(1.0, edge / 0.35)

        expected_acc = 0.50 + 0.22 * confidence

        return PredictionResult(
            ts=now,
            bar=self.bar,
            direction=direction,
            prob_up=prob_up,
            prob_down=prob_down,
            confidence=float(confidence),
            signal_strength=raw_score,
            expected_accuracy=round(expected_acc, 3),
            meta={
                "z": round(float(z), 4),
                "mom": round(float(mom), 6),
                "vol_ratio": round(vol_ratio, 3),
                "last_close": float(close.iloc[-1]),
                "n_bars": len(df),
            },
        )
