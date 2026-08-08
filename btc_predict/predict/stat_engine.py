"""
统计引擎：current_return_z 分桶概率模型

思路对齐 bocaiji 的「统计引擎」：
- 计算当前周期内收益率的 z-score
- 按历史分桶统计「下一根方向」的经验概率
- 输出方向、涨跌概率、信号强度、历史强度分位、预期准确率
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .single_bar import PredictionResult

logger = logging.getLogger("btc_predict.predict.stat_engine")


def _safe_pct(series: pd.Series) -> pd.Series:
    return series.pct_change().replace([np.inf, -np.inf], np.nan)


class StatBucketEngine:
    """
    current_return_z 分桶概率模型。

    用历史 1m 收益构建经验分布，把当前 z 映射到分桶后的
    P(下一根上涨)，并给出信号强度与历史分位。
    """

    def __init__(
        self,
        bar: str = "1m",
        lookback: int = 300,
        z_window: int = 60,
        n_bins: int = 11,
        neutral_edge: float = 0.08,
    ) -> None:
        self.bar = bar
        self.lookback = lookback
        self.z_window = z_window
        self.n_bins = n_bins
        self.neutral_edge = neutral_edge
        # 运行时缓存最近一次分桶样本数，供前端展示
        self._last_bin_count: int = 0

    def _compute_z_and_forward(
        self, close: pd.Series
    ) -> Tuple[pd.Series, pd.Series]:
        """返回 (z_series, next_up 0/1)。"""
        ret = _safe_pct(close)
        mu = ret.rolling(self.z_window, min_periods=max(10, self.z_window // 3)).mean()
        sigma = ret.rolling(self.z_window, min_periods=max(10, self.z_window // 3)).std(ddof=1)
        z = (ret - mu) / sigma.replace(0, np.nan)
        # 下一根是否上涨（以 close 变化为准）
        next_up = (close.shift(-1) > close).astype(float)
        next_up.iloc[-1] = np.nan  # 最后一根没有未来
        return z, next_up

    def predict(self, candles: pd.DataFrame) -> PredictionResult:
        now = datetime.now(timezone.utc)

        if candles is None or len(candles) < max(40, self.z_window):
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

        df = candles.tail(self.lookback).copy()
        close = df["close"].astype(float)
        z, next_up = self._compute_z_and_forward(close)

        valid = pd.DataFrame({"z": z, "up": next_up}).dropna()
        if len(valid) < 30:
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

        # 等频分桶（按历史 z 分位数），更稳健
        try:
            valid["bin"] = pd.qcut(valid["z"], q=self.n_bins, duplicates="drop")
        except ValueError:
            valid["bin"] = pd.cut(valid["z"], bins=self.n_bins)

        # 找当前 z 落在哪个桶
        # 用每个桶的中位数距离最近
        bin_stats = valid.groupby("bin", observed=True).agg(
            prob_up=("up", "mean"),
            count=("up", "count"),
            z_mid=("z", "median"),
        )
        if bin_stats.empty:
            prob_up = 0.5
            bin_count = 0
        else:
            dists = (bin_stats["z_mid"] - current_z).abs()
            nearest = dists.idxmin()
            row = bin_stats.loc[nearest]
            prob_up = float(row["prob_up"])
            bin_count = int(row["count"])

        self._last_bin_count = bin_count
        prob_up = float(np.clip(prob_up, 0.05, 0.95))
        prob_down = 1.0 - prob_up

        # 信号强度：偏离 0.5 的程度，再结合 |z|
        edge = abs(prob_up - 0.5)
        strength = float(np.clip((prob_up - 0.5) * 2.5 + 0.15 * np.tanh(current_z), -1.0, 1.0))

        # 历史强度分位：当前 |strength| 在历史 |prob-0.5| 中的分位
        hist_edge = (bin_stats["prob_up"] - 0.5).abs()
        if len(hist_edge) > 0:
            percentile = float((hist_edge <= edge).mean())
        else:
            percentile = 0.5

        if edge < self.neutral_edge:
            direction = "NEUTRAL"
            confidence = edge / self.neutral_edge * 0.35
        else:
            direction = "UP" if prob_up >= 0.5 else "DOWN"
            confidence = min(1.0, edge / 0.30)

        expected_acc = 0.50 + 0.20 * confidence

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
                "strength_percentile": round(percentile, 3),
                "n_history": len(valid),
            },
        )

    @property
    def last_bin_count(self) -> int:
        return self._last_bin_count
