"""偏差调优 / 概率校准（轻量，避免首请求卡死）。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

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
        temperature: float = 1.05,
        bias: float = 0.0,
        min_t: float = 0.90,
        max_t: float = 1.45,
        mix: float = 0.35,
    ) -> None:
        self.temperature = temperature
        self.bias = bias
        self.min_t = min_t
        self.max_t = max_t
        self.mix = mix
        self._load()

    def _load(self) -> None:
        if STATE_PATH.exists():
            try:
                data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
                self.temperature = float(
                    np.clip(data.get("temperature", self.temperature), self.min_t, self.max_t)
                )
                self.bias = float(np.clip(data.get("bias", self.bias), -0.10, 0.10))
            except Exception as e:
                logger.debug("calibration load fail: %s", e)

    def save(self) -> None:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(
            json.dumps({"temperature": self.temperature, "bias": self.bias}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def apply(self, prob_up: float) -> float:
        z = _logit(prob_up) / max(self.temperature, 1e-6) + self.bias
        cal = float(np.clip(_sigmoid(z), 0.08, 0.92))
        out = self.mix * cal + (1.0 - self.mix) * float(prob_up)
        return float(np.clip(out, 0.08, 0.92))

    def apply_light(self, prob_up: float) -> float:
        z = _logit(prob_up) / max(self.temperature, 1e-6) + 0.5 * self.bias
        cal = float(np.clip(_sigmoid(z), 0.08, 0.92))
        mix = min(0.25, self.mix)
        out = mix * cal + (1.0 - mix) * float(prob_up)
        return float(np.clip(out, 0.08, 0.92))

    def fit_from_scores(self, raw_probs: np.ndarray, outcomes: np.ndarray) -> Dict[str, float]:
        raw_probs = np.asarray(raw_probs, dtype=float)
        outcomes = np.asarray(outcomes, dtype=float)
        mask = np.isfinite(raw_probs) & np.isfinite(outcomes)
        raw_probs, outcomes = raw_probs[mask], outcomes[mask]
        if len(raw_probs) < 30:
            return {"temperature": self.temperature, "bias": self.bias, "n": len(raw_probs)}

        best = (1e9, self.temperature, self.bias)
        for T in np.linspace(self.min_t, self.max_t, 7):
            for b in np.linspace(-0.10, 0.10, 9):
                cal = np.array([_sigmoid(_logit(p) / T + b) for p in raw_probs])
                mixed = self.mix * cal + (1.0 - self.mix) * raw_probs
                brier = float(np.mean((mixed - outcomes) ** 2))
                if brier < best[0]:
                    best = (brier, float(T), float(b))

        self.temperature, self.bias = best[1], best[2]
        self.save()
        logger.info(
            "calibration fit T=%.3f bias=%.3f brier=%.5f n=%d",
            self.temperature, self.bias, best[0], len(raw_probs),
        )
        return {
            "temperature": self.temperature,
            "bias": self.bias,
            "brier": best[0],
            "n": len(raw_probs),
        }

    def fit_from_candles_and_engine(
        self, candles: pd.DataFrame, score_fn, lookback: int = 160
    ) -> Dict[str, float]:
        """只用滚动短窗采样，禁止 iloc[:i] 全历史切片（否则上千根会卡死）。"""
        if candles is None or len(candles) < 80:
            return {"temperature": self.temperature, "bias": self.bias, "n": 0}
        df = candles.tail(min(len(candles), lookback + 40)).copy()
        if "confirm" in df.columns and len(df) > 1 and int(df["confirm"].iloc[-1]) == 0:
            df = df.iloc[:-1]
        close = df["close"].astype(float).values
        n = len(df)
        win = 80
        max_pts = 40
        start = win
        span = max(1, n - 1 - start)
        step = max(1, span // max_pts)

        probs: List[float] = []
        ys: List[float] = []
        for i in range(start, n - 1, step):
            sub = df.iloc[max(0, i - win + 1) : i + 1]
            try:
                p = float(score_fn(sub))
            except Exception:
                continue
            if not np.isfinite(p):
                continue
            probs.append(p)
            ys.append(1.0 if close[i + 1] > close[i] else 0.0)
            if len(probs) >= max_pts:
                break

        if len(probs) < 25:
            return {"temperature": self.temperature, "bias": self.bias, "n": len(probs)}
        return self.fit_from_scores(np.array(probs), np.array(ys))
