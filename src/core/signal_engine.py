"""统一信号引擎：已收盘历史 → P(UP/DOWN/NEUTRAL) → 方向信号 + 置信度。

实盘（市场循环 / 未来预测）与回测共用同一套决策逻辑，保证
「回测里赚钱的信号 = 实盘会发的信号」。执行层面的过滤（冷却、成本覆盖、
小时限频）仍在 trader / backtest engine 内。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class Signal:
    direction: str          # UP | DOWN | NEUTRAL
    confidence: float       # 0~1，取 max 类别概率
    prob_up: float
    prob_down: float
    prob_neutral: float
    tradeable: bool         # 是否通过方向/间隔/置信度门槛
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "direction": self.direction,
            "confidence": round(self.confidence, 4),
            "prob_up": round(self.prob_up, 4),
            "prob_down": round(self.prob_down, 4),
            "prob_neutral": round(self.prob_neutral, 4),
            "tradeable": self.tradeable,
            "reason": self.reason,
        }


class SignalEngine:
    """概率 → 方向。门槛参数集中在此，三端一致。"""

    def __init__(
        self,
        min_class_prob: float = 0.55,   # max(prob_up, prob_down) 低于此值视为震荡
        min_gap: float = 0.18,          # |p_up - p_down| 低于此值视为震荡
        min_confidence: float = 0.55,   # tradeable 的置信度门槛
    ):
        self.min_class_prob = float(min_class_prob)
        self.min_gap = float(min_gap)
        self.min_confidence = float(min_confidence)

    @classmethod
    def from_config(cls, config=None) -> "SignalEngine":
        """从 config.yaml signal 段读取门槛。"""
        from src.config import get_config
        cfg = (config or get_config()).get_section("signal") or {}
        return cls(
            min_class_prob=cfg.get("min_class_prob", 0.55),
            min_gap=cfg.get("min_prob_gap", 0.18),
            min_confidence=cfg.get("min_confidence", 0.55),
        )

    @staticmethod
    def _normalize_proba(proba_row: np.ndarray) -> tuple:
        """把任意形状的概率行压成 (p_down, p_neutral, p_up)。"""
        p = np.asarray(proba_row, dtype=float).reshape(-1)
        if p.size < 3:
            pad = np.full(3 - p.size, 1.0 / 3.0)
            p = np.concatenate([p, pad])
        p = np.clip(p[:3], 1e-6, 1.0)
        p = p / p.sum()
        return float(p[0]), float(p[1]), float(p[2])

    def decide(self, proba_row: np.ndarray) -> Signal:
        p_down, p_neu, p_up = self._normalize_proba(proba_row)
        diff = p_up - p_down
        max_dir = max(p_up, p_down)

        if abs(diff) < self.min_gap or max_dir < self.min_class_prob:
            direction, reason = "NEUTRAL", "gap/prob below threshold"
        elif diff > 0:
            direction, reason = "UP", "model edge"
        else:
            direction, reason = "DOWN", "model edge"

        confidence = max(p_up, p_down, p_neu)
        tradeable = direction in ("UP", "DOWN") and confidence >= self.min_confidence
        return Signal(
            direction=direction,
            confidence=confidence,
            prob_up=p_up,
            prob_down=p_down,
            prob_neutral=p_neu,
            tradeable=tradeable,
            reason=reason if tradeable else f"{reason}; conf {confidence:.2f} below {self.min_confidence:.2f}"
            if direction != "NEUTRAL" else reason,
        )

    def predict_signals(self, proba: np.ndarray, min_confidence: Optional[float] = None) -> np.ndarray:
        """批量版本：返回类别标签数组（0=DOWN, 1=NEUTRAL, 2=UP），用于回测。"""
        proba = np.asarray(proba, dtype=float)
        if proba.ndim != 2 or proba.shape[1] < 3:
            labels = np.full(len(proba), 1)
            return labels
        thr = self.min_confidence if min_confidence is None else float(min_confidence)
        labels = np.full(len(proba), 1, dtype=int)
        p_down, p_neu, p_up = proba[:, 0], proba[:, 1], proba[:, 2]
        diff = p_up - p_down
        max_dir = np.maximum(p_up, p_down)
        conf = proba.max(axis=1)
        up_mask = (diff >= self.min_gap) & (max_dir >= self.min_class_prob) & (conf >= thr)
        down_mask = (diff <= -self.min_gap) & (max_dir >= self.min_class_prob) & (conf >= thr)
        labels[up_mask] = 2
        labels[down_mask] = 0
        return labels
