"""方向判定：只输出 UP / DOWN（无 NEUTRAL）。

BTC 5m 收盘价完全相等概率极低；产品语义是下一根涨跌二分类。
prob_up == 0.5 时默认 UP（可视为微弱看涨，避免第三态）。
"""

from __future__ import annotations

from typing import Any, Dict


def direction_from_prob(prob_up: float) -> Dict[str, Any]:
    p = float(prob_up)
    if p != p:  # NaN
        p = 0.5
    p = min(0.999, max(0.001, p))
    direction = "UP" if p >= 0.5 else "DOWN"
    edge = abs(p - 0.5)
    # 置信度：距 0.5 的边缘，0.25 边沿≈满分
    confidence = float(min(1.0, edge / 0.25))
    return {
        "direction": direction,
        "prob_up": p,
        "prob_down": 1.0 - p,
        "confidence": confidence,
        "edge": edge,
    }
