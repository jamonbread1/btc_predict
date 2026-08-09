"""
统计引擎：current_return_z 分桶概率模型（优化版）

改进：
- 预测时优先使用已收盘 1m，降低未完成 K 线噪声
- 分桶用区间边界匹配，而非仅最近中位数
- Laplace 平滑，小样本桶不极端
- 置信度随桶内样本数衰减
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .single_bar import PredictionResult

logger = logging.getLogger("btc_predict.predict.stat_engine")


def _safe_pct(series: pd.Series) -> pd.Series:
    return series.pct_change().replace([np.inf, -np.inf], np.nan)


def _prefer_closed(df: pd.DataFrame) -> pd.DataFrame:
    """若存在 confirm 列，去掉未收盘最后一根。"""
    if df is None or df.empty:
        return df
    if "confirm" in df.columns:
        # OKX: confirm=0 表示未完成
        if int(df["confirm"].iloc[-1]) == 0 and len(df) > 1:
            return df.iloc[:-1].copy()
    return df


class StatBucketEngine:
    def __init__(
        self,
        bar: str = "1m",
        lookback: int = 400,
        z_window: int = 60,
        n_bins: int = 9,
        neutral_edge: float = 0.06,
        min_bin_count: int = 8,
        laplace_alpha: float = 2.0,
    ) -> None:
        self.bar = bar
        self.lookback = lookback
        self.z_window = z_window
        self.n_bins = n_bins
        self.neutral_edge = neutral_edge
        self.min_bin_count = min_bin_count
        self.laplace_alpha = laplace_alpha
        self._last_bin_count: int = 0

    def _compute_z_and_forward(
        self, close: pd.Series
    ) -> Tuple[pd.Series, pd.Series]:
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

        if candles is None or len(candles) < max(50, self.z_window):
            return PredictionResult(
                ts=now,
                bar=self.bar,
                direction="NEUTRAL",
                prob_up=0.5,
                prob_down=0.5,
                confidence=0.0,
                signal_strength=0.0,
                meta={"engine": "stat_bucket", "reason": "insufficient_data"},
            )

        df = _prefer_closed(candles).tail(self.lookback).copy()
        close = df["close"].astype(float)
        z, next_up = self._compute_z_and_forward(close)

        valid = pd.DataFrame({"z": z, "up": next_up}).dropna()
        if len(valid) < 40:
            return PredictionResult(
                ts=now,
                bar=self.bar,
                direction="NEUTRAL",
                prob_up=0.5,
                prob_down=0.5,
                confidence=0.0,
                signal_strength=0.0,
                meta={"engine": "stat_bucket", "reason": "insufficient_valid"},
            )

        current_z = float(z.iloc[-1]) if pd.notna(z.iloc[-1]) else 0.0

        # 等频分桶
        try:
            cats, bins = pd.qcut(
                valid["z"], q=self.n_bins, duplicates="drop", retbins=True
            )
            valid = valid.copy()
            valid["bin"] = cats
        except ValueError:
            cats, bins = pd.cut(valid["z"], bins=self.n_bins, retbins=True)
            valid = valid.copy()
            valid["bin"] = cats

        # 当前 z 落入哪个区间
        bin_idx = int(np.digitize([current_z], bins[1:-1])[0])
        bin_idx = min(max(bin_idx, 0), len(bins) - 2)

        # 按 bin 统计
        grouped = valid.groupby("bin", observed=True)
        bin_stats = grouped.agg(
            up_sum=("up", "sum"),
            count=("up", "count"),
            z_mid=("z", "median"),
        )

        # 找到对应区间的行（通过 z_mid 与 bins 对齐，或按顺序）
        if bin_stats.empty:
            prob_up = 0.5
            bin_count = 0
        else:
            # 用 digitize 索引近似对应分组顺序
            stats_list = list(bin_stats.itertuples())
            idx = min(bin_idx, len(stats_list) - 1)
            row = stats_list[idx]
            up_sum = float(row.up_sum)
            bin_count = int(row.count)
            # Laplace 平滑: (up + α) / (n + 2α)
            a = self.laplace_alpha
            prob_up = (up_sum + a) / (bin_count + 2 * a)

            # 若样本过少，向 0.5 收缩
            if bin_count < self.min_bin_count:
                w = bin_count / self.min_bin_count
                prob_up = 0.5 * (1 - w) + prob_up * w

        self._last_bin_count = bin_count
        prob_up = float(np.clip(prob_up, 0.08, 0.92))
        prob_down = 1.0 - prob_up

        edge = abs(prob_up - 0.5)
        # 样本不足时压低强度
        sample_factor = min(1.0, bin_count / max(self.min_bin_count * 2, 1))
        strength = float(
            np.clip((prob_up - 0.5) * 2.2 * sample_factor + 0.1 * np.tanh(current_z), -1.0, 1.0)
        )

        hist_edge = (bin_stats["up_sum"] / bin_stats["count"].clip(lower=1) - 0.5).abs()
        percentile = float((hist_edge <= edge).mean()) if len(hist_edge) else 0.5

        if edge < self.neutral_edge or sample_factor < 0.4:
            direction = "NEUTRAL"
            confidence = edge / max(self.neutral_edge, 1e-6) * 0.3 * sample_factor
        else:
            direction = "UP" if prob_up >= 0.5 else "DOWN"
            confidence = min(1.0, edge / 0.28) * sample_factor

        expected_acc = 0.50 + 0.18 * confidence

        return PredictionResult(
            ts=now,
            bar=self.bar,
            direction=direction,
            prob_up=prob_up,
            prob_down=prob_down,
            confidence=float(confidence),
            signal_strength=strength,
            expected_accuracy=round(expected_acc, 3),
            meta={
                "engine": "stat_bucket",
                "current_z": round(current_z, 4),
                "bin_count": bin_count,
                "bin_idx": bin_idx,
                "strength_percentile": round(percentile, 3),
                "n_history": len(valid),
                "sample_factor": round(sample_factor, 3),
            },
        )

    @property
    def last_bin_count(self) -> int:
        return self._last_bin_count
