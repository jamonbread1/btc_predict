"""
因子引擎（轻量版）

当前实现：多因子线性组合 + 逻辑映射概率。
后续可无缝替换为 LGBM / 自动挖掘出的因子库模型，
对外接口保持 PredictionResult 不变。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .single_bar import PredictionResult

logger = logging.getLogger("btc_predict.predict.factor_engine")


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=period // 2).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=period // 2).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


class FactorEngine:
    """
    轻量因子引擎。

    因子示例：
    - ret_z：短期收益 z-score
    - mom_5：5 根动量
    - rsi_14 偏离 50
    - vol_ratio：波动率相对水平
    - range_pos：当前价在近期高低区间中的位置
    """

    def __init__(
        self,
        bar: str = "1m",
        lookback: int = 120,
        z_window: int = 30,
        neutral_threshold: float = 0.10,
    ) -> None:
        self.bar = bar
        self.lookback = lookback
        self.z_window = z_window
        self.neutral_threshold = neutral_threshold

    def _features(self, df: pd.DataFrame) -> Dict[str, float]:
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        vol = df["vol"].astype(float) if "vol" in df.columns else pd.Series(1.0, index=df.index)

        ret = close.pct_change()
        window = min(self.z_window, len(ret.dropna()))
        mu = ret.iloc[-window:].mean()
        sigma = ret.iloc[-window:].std(ddof=1) or 1e-8
        ret_z = float((ret.iloc[-1] - mu) / sigma) if pd.notna(ret.iloc[-1]) else 0.0

        mom_5 = float(ret.iloc[-5:].sum()) if len(ret) >= 5 else 0.0
        rsi = _rsi(close, 14)
        rsi_dev = float((rsi.iloc[-1] - 50) / 50) if pd.notna(rsi.iloc[-1]) else 0.0

        vol_short = ret.iloc[-window:].std() or 1e-8
        vol_long = ret.std() or 1e-8
        vol_ratio = float(vol_short / vol_long)

        hh = high.iloc[-window:].max()
        ll = low.iloc[-window:].min()
        range_pos = float((close.iloc[-1] - ll) / (hh - ll + 1e-12))

        return {
            "ret_z": ret_z,
            "mom_5": mom_5,
            "rsi_dev": rsi_dev,
            "vol_ratio": vol_ratio,
            "range_pos": range_pos,
        }

    def predict(self, candles: pd.DataFrame) -> PredictionResult:
        now = datetime.now(timezone.utc)

        if candles is None or len(candles) < 40:
            return PredictionResult(
                ts=now,
                bar=self.bar,
                direction="NEUTRAL",
                prob_up=0.5,
                prob_down=0.5,
                confidence=0.0,
                signal_strength=0.0,
                meta={"engine": "factor", "reason": "insufficient_data"},
            )

        df = candles.tail(self.lookback).copy()
        feat = self._features(df)

        # 手工权重（后续可被自动挖掘/ LGBM 替代）
        # 正权重 -> 推高 P(up)
        score = (
            0.40 * np.tanh(feat["ret_z"])
            + 0.25 * np.tanh(feat["mom_5"] * 80)
            + 0.20 * np.tanh(feat["rsi_dev"] * 1.5)
            - 0.10 * np.tanh(feat["vol_ratio"] - 1.0)
            + 0.05 * (feat["range_pos"] - 0.5) * 2
        )
        score = float(np.clip(score, -1.0, 1.0))

        prob_up = 1.0 / (1.0 + np.exp(-2.4 * score))
        prob_up = float(np.clip(prob_up, 0.05, 0.95))
        prob_down = 1.0 - prob_up

        edge = abs(prob_up - 0.5)
        if edge < self.neutral_threshold:
            direction = "NEUTRAL"
            confidence = edge / self.neutral_threshold * 0.4
        else:
            direction = "UP" if prob_up > 0.5 else "DOWN"
            confidence = min(1.0, edge / 0.32)

        expected_acc = 0.50 + 0.24 * confidence

        return PredictionResult(
            ts=now,
            bar=self.bar,
            direction=direction,
            prob_up=prob_up,
            prob_down=prob_down,
            confidence=float(confidence),
            signal_strength=score,
            expected_accuracy=round(expected_acc, 3),
            meta={
                "engine": "factor",
                "features": {k: round(v, 5) for k, v in feat.items()},
                "strength_percentile": round(min(1.0, abs(score)), 3),
            },
        )
