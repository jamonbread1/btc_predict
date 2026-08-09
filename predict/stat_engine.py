"""统计引擎：z 分桶概率（更长历史、更少桶、邻桶平滑）。"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Tuple

import numpy as np
import pandas as pd

from .single_bar import PredictionResult

logger = logging.getLogger("predict.stat_engine")


def _safe_pct(series: pd.Series) -> pd.Series:
    return series.pct_change().replace([np.inf, -np.inf], np.nan)


def _prefer_closed(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if "confirm" in df.columns and int(df["confirm"].iloc[-1]) == 0 and len(df) > 1:
        return df.iloc[:-1].copy()
    return df


class StatBucketEngine:
    def __init__(
        self,
        bar: str = "1m",
        lookback: int = 1500,
        z_window: int = 60,
        n_bins: int = 4,
        neutral_edge: float = 0.04,
        min_bin_count: int = 25,
        laplace_alpha: float = 1.0,
    ) -> None:
        self.bar = bar
        self.lookback = lookback
        self.z_window = z_window
        self.n_bins = n_bins
        self.neutral_edge = neutral_edge
        self.min_bin_count = min_bin_count
        self.laplace_alpha = laplace_alpha
        self._last_bin_count: int = 0

    def _compute_z_and_forward(self, close: pd.Series) -> Tuple[pd.Series, pd.Series]:
        ret = _safe_pct(close)
        min_p = max(10, self.z_window // 3)
        mu = ret.rolling(self.z_window, min_periods=min_p).mean()
        sigma = ret.rolling(self.z_window, min_periods=min_p).std(ddof=1)
        z = (ret - mu) / sigma.replace(0, np.nan)
        next_up = (close.shift(-1) > close).astype(float)
        next_up.iloc[-1] = np.nan
        return z, next_up

    def predict(self, candles: pd.DataFrame) -> PredictionResult:
        now = datetime.now(timezone.utc)
        if candles is None or len(candles) < max(80, self.z_window):
            return PredictionResult(
                ts=now, bar=self.bar, direction="NEUTRAL",
                prob_up=0.5, prob_down=0.5, confidence=0.0, signal_strength=0.0,
                meta={"engine": "stat_bucket", "reason": "insufficient_data"},
            )

        df = _prefer_closed(candles).tail(self.lookback).copy()
        close = df["close"].astype(float)
        z, next_up = self._compute_z_and_forward(close)
        valid = pd.DataFrame({"z": z, "up": next_up}).dropna()
        if len(valid) < 100:
            return PredictionResult(
                ts=now, bar=self.bar, direction="NEUTRAL",
                prob_up=0.5, prob_down=0.5, confidence=0.0, signal_strength=0.0,
                meta={"engine": "stat_bucket", "reason": "insufficient_valid", "n": len(valid)},
            )

        current_z = float(z.iloc[-1]) if pd.notna(z.iloc[-1]) else 0.0

        # 固定分位边界（基于历史 valid），当前点用 digitize，避免每根重切导致抖动
        try:
            qs = np.linspace(0, 1, self.n_bins + 1)
            edges = np.unique(np.quantile(valid["z"].values, qs))
            if len(edges) < 3:
                edges = np.linspace(valid["z"].min(), valid["z"].max(), self.n_bins + 1)
        except Exception:
            edges = np.linspace(float(valid["z"].min()), float(valid["z"].max()), self.n_bins + 1)

        # bin id: 0 .. n-1
        bin_ids = np.digitize(valid["z"].values, edges[1:-1], right=False)
        bin_ids = np.clip(bin_ids, 0, len(edges) - 2)
        valid = valid.copy()
        valid["bin"] = bin_ids

        cur_bin = int(np.digitize([current_z], edges[1:-1], right=False)[0])
        cur_bin = int(np.clip(cur_bin, 0, len(edges) - 2))

        grouped = valid.groupby("bin", observed=True)
        bin_stats = grouped.agg(up_sum=("up", "sum"), count=("up", "count"))

        # 确保每个可能桶都有行（缺失记 0）
        all_bins = list(range(len(edges) - 1))
        bin_stats = bin_stats.reindex(all_bins, fill_value=0)

        stats_list = list(bin_stats.itertuples())
        n_stats = len(stats_list)
        idx = min(max(cur_bin, 0), n_stats - 1)

        # 邻桶加权：本桶 0.6 + 左右 0.2
        weights = []
        for j, w in ((idx - 1, 0.2), (idx, 0.6), (idx + 1, 0.2)):
            if 0 <= j < n_stats:
                weights.append((stats_list[j], w))
        w_sum = sum(w for _, w in weights) or 1.0
        total_c = sum(float(r.count) * w for r, w in weights) / w_sum
        total_up = sum(float(r.up_sum) * w for r, w in weights) / w_sum
        raw_count = int(stats_list[idx].count)

        a = self.laplace_alpha
        prob_up = (total_up + a) / (total_c + 2 * a) if (total_c + 2 * a) > 0 else 0.5

        # 样本不足时向 0.5 收缩（但比旧版更轻）
        if raw_count < self.min_bin_count:
            w = raw_count / max(self.min_bin_count, 1)
            prob_up = 0.5 * (1 - w) + float(prob_up) * w

        self._last_bin_count = raw_count
        prob_up = float(np.clip(prob_up, 0.12, 0.88))
        edge = abs(prob_up - 0.5)
        sample_factor = min(1.0, raw_count / max(self.min_bin_count, 1))
        strength = float(
            np.clip((prob_up - 0.5) * 2.0 * sample_factor + 0.06 * np.tanh(current_z), -1.0, 1.0)
        )

        if edge < self.neutral_edge or sample_factor < 0.30:
            direction = "NEUTRAL"
            confidence = edge / max(self.neutral_edge, 1e-6) * 0.40 * max(sample_factor, 0.25)
        else:
            direction = "UP" if prob_up >= 0.5 else "DOWN"
            confidence = min(1.0, edge / 0.22) * max(sample_factor, 0.45)

        return PredictionResult(
            ts=now,
            bar=self.bar,
            direction=direction,
            prob_up=prob_up,
            prob_down=1.0 - prob_up,
            confidence=float(confidence),
            signal_strength=strength,
            expected_accuracy=round(0.50 + 0.18 * confidence, 3),
            meta={
                "engine": "stat_bucket",
                "current_z": round(current_z, 4),
                "bin_count": raw_count,
                "bin_idx": idx,
                "n_history": len(valid),
                "n_bins": self.n_bins,
                "sample_factor": round(sample_factor, 3),
            },
        )

    @property
    def last_bin_count(self) -> int:
        return self._last_bin_count
