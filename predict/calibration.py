"""
偏差调优 / 概率校准
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("predict.calibration")

STATE_PATH = Path(__file__).resolve().parents[1] / "runtime_cache" / "calibration_state.json"


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1 - 1e-4))
    return float(np.log(p / (1 - p)))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


class ProbabilityCalibrator:
    def __init__(
        self,
        temperature: float = 1.15,
        bias: float = 0.0,
        min_t: float = 0.7,
        max_t: float = 2.5,
    ) -> None:
        self.temperature = temperature
        self.bias = bias
        self.min_t = min_t
        self.max_t = max_t
        self._load()

    def _load(self) -> None:
        if STATE_PATH.exists():
            try:
                data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
                self.temperature = float(data.get("temperature", self.temperature))
                self.bias = float(data.get("bias", self.bias))
            except Exception as e:
                logger.debug("calibration load fail: %s", e)

    def save(self) -> None:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(
            json.dumps(
                {"temperature": self.temperature, "bias": self.bias},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def apply(self, prob_up: float) -> float:
        z = _logit(prob_up) / max(self.temperature, 1e-6) + self.bias
        return float(np.clip(_sigmoid(z), 0.05, 0.95))

    def fit_from_scores(
        self,
        raw_probs: np.ndarray,
        outcomes: np.ndarray,
    ) -> Dict[str, float]:
        raw_probs = np.asarray(raw_probs, dtype=float)
        outcomes = np.asarray(outcomes, dtype=float)
        mask = np.isfinite(raw_probs) & np.isfinite(outcomes)
        raw_probs, outcomes = raw_probs[mask], outcomes[mask]
        if len(raw_probs) < 40:
            return {"temperature": self.temperature, "bias": self.bias, "n": len(raw_probs)}

        best = (1e9, self.temperature, self.bias)
        for T in np.linspace(self.min_t, self.max_t, 12):
            for b in np.linspace(-0.35, 0.35, 11):
                cal = np.array([_sigmoid(_logit(p) / T + b) for p in raw_probs])
                brier = float(np.mean((cal - outcomes) ** 2))
                if brier < best[0]:
                    best = (brier, float(T), float(b))

        self.temperature, self.bias = best[1], best[2]
        self.save()
        logger.info(
            "calibration fit T=%.3f bias=%.3f brier=%.5f n=%d",
            self.temperature,
            self.bias,
            best[0],
            len(raw_probs),
        )
        return {
            "temperature": self.temperature,
            "bias": self.bias,
            "brier": best[0],
            "n": len(raw_probs),
        }

    def fit_from_candles_and_engine(
        self,
        candles: pd.DataFrame,
        score_fn,
        lookback: int = 120,
    ) -> Dict[str, float]:
        if candles is None or len(candles) < lookback + 10:
            return {"temperature": self.temperature, "bias": self.bias, "n": 0}

        df = candles.copy()
        if "confirm" in df.columns and len(df) > 1 and int(df["confirm"].iloc[-1]) == 0:
            df = df.iloc[:-1]

        close = df["close"].astype(float).values
        probs: List[float] = []
        ys: List[float] = []
        start = max(50, len(df) - lookback)
        for i in range(start, len(df) - 1):
            sub = df.iloc[: i + 1]
            try:
                p = float(score_fn(sub))
            except Exception:
                continue
            if not np.isfinite(p):
                continue
            y = 1.0 if close[i + 1] > close[i] else 0.0
            probs.append(p)
            ys.append(y)

        if len(probs) < 30:
            return {"temperature": self.temperature, "bias": self.bias, "n": len(probs)}
        return self.fit_from_scores(np.array(probs), np.array(ys))
