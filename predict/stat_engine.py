"""统计引擎：current_return_z 分桶概率。"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Tuple

import numpy as np
import pandas as pd

from .single_bar import PredictionResult

logger = logging.getLogger("predict.stat_engine")


def _prefer_closed(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if "confirm" in df.columns and len(df) > 1 and int(df["confirm"].iloc[-1]) == 0:
        return df.iloc[:-1].copy()
    return df


class StatBucketEngine:
    def __init__(self, bar: str = "1m", lookback: int = 400, z_window: int = 60,
                 n_bins: int = 9, neutral_edge: float = 0.06,
                 min_bin_count: int = 8, laplace_alpha: float = 2.0) -> None:
        self.bar = bar
        self.lookback = lookback
        self.z_window = z_window
        self.n_bins = n_bins
        self.neutral_edge = neutral_edge
        self.min_bin_count = min_bin_count
        self.laplace_alpha = laplace_alpha
        self._last_bin_count = 0

    def _compute_z_and_forward(self, close: pd.Series) -> Tuple[pd.Series, pd.Series]:
        ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
        min_p = max(10, self.z_window // 3)
        mu = ret.rolling(self.z_window, min_periods=min_p).mean()
        sigma = ret.rolling(self.z_window, min_periods=min_p).std(ddof=1)
        z = (ret - mu) / sigma.replace(0, np.nan)
        next_up = (close.shift(-1) > close).astype(float)
        next_up.iloc[-1] = np.nan
        return z, next_up

    def predict(self, candles: pd.DataFrame) -> PredictionResult:
        now = datetime.now(timezone.utc)
        if candles is None or len(candles) < max(50, self.z_window):
            return PredictionResult(ts=now, bar=self.bar, direction="NEUTRAL",
                prob_up=0.5, prob_down=0.5, confidence=0.0, signal_strength=0.0,
                meta={"engine": "stat_bucket", "reason": "insufficient_data"})
        df = _prefer_closed(candles).tail(self.lookback).copy()
        close = df["close"].astype(float)
        z, next_up = self._compute_z_and_forward(close)
        valid = pd.DataFrame({"z": z, "up": next_up}).dropna()
        if len(valid) < 40:
            return PredictionResult(ts=now, bar=self.bar, direction="NEUTRAL",
                prob_up=0.5, prob_down=0.5, confidence=0.0, signal_strength=0.0,
                meta={"engine": "stat_bucket", "reason": "insufficient_valid"})
        current_z = float(z.iloc[-1]) if pd.notna(z.iloc[-1]) else 0.0
        try:
            cats, bins = pd.qcut(valid["z"], q=self.n_bins, duplicates="drop", retbins=True)
        except ValueError:
            cats, bins = pd.cut(valid["z"], bins=self.n_bins, retbins=True)
        valid = valid.copy()
        valid["bin"] = cats
        bin_idx = int(np.digitize([current_z], bins[1:-1])[0])
        bin_idx = min(max(bin_idx, 0), len(bins) - 2)
        grouped = valid.groupby("bin", observed=True)
        bin_stats = grouped.agg(up_sum=("up", "sum"), count=("up", "count"), z_mid=("z", "median"))
        if bin_stats.empty:
            prob_up, bin_count = 0.5, 0
        else:
            stats_list = list(bin_stats.itertuples())
            idx = min(bin_idx, len(stats_list) - 1)
            row = stats_list[idx]
            up_sum, bin_count = float(row.up_sum), int(row.count)
            a = self.laplace_alpha
            prob_up = (up_sum + a) / (bin_count + 2 * a)
            if bin_count < self.min_bin_count:
                w = bin_count / self.min_bin_count
                prob_up = 0.5 * (1 - w) + prob_up * w
        self._last_bin_count = bin_count
        prob_up = float(np.clip(prob_up, 0.08, 0.92))
        edge = abs(prob_up - 0.5)
        sample_factor = min(1.0, bin_count / max(self.min_bin_count * 2, 1))
        strength = float(np.clip((prob_up - 0.5) * 2.2 * sample_factor + 0.1 * np.tanh(current_z), -1.0, 1.0))
        if edge < self.neutral_edge or sample_factor < 0.4:
            direction = "NEUTRAL"
            confidence = edge / max(self.neutral_edge, 1e-6) * 0.3 * sample_factor
        else:
            direction = "UP" if prob_up >= 0.5 else "DOWN"
            confidence = min(1.0, edge / 0.28) * sample_factor
        return PredictionResult(
            ts=now, bar=self.bar, direction=direction,
            prob_up=prob_up, prob_down=1.0 - prob_up,
            confidence=float(confidence), signal_strength=strength,
            expected_accuracy=round(0.50 + 0.18 * confidence, 3),
            meta={"engine": "stat_bucket", "current_z": round(current_z, 4),
                  "bin_count": bin_count, "n_history": len(valid)},
        )

    @property
    def last_bin_count(self) -> int:
        return self._last_bin_count
