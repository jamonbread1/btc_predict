"""
统一信号引擎（实盘 = 回测，禁止未来函数）。

决策链（仅用 t 及以前）：
  1. 模型给出下一根 5m 的方向概率
  2. conf = max(P) > min_confidence（默认 0.50）
  3. 预期幅度覆盖 maker 手续费 + 滑点 + 资金费
  4. 通过则输出限价 + 止盈 + 止损
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class SignalDecision:
    action: str          # SKIP | LONG | SHORT
    side: str            # buy | sell | ""
    confidence: float
    expected_move: float
    cost_threshold: float
    limit_price: float
    take_profit: float
    stop_loss: float
    reason: str
    pred_dir: str        # UP | DOWN | NEUTRAL

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SignalEngine:
    def __init__(
        self,
        min_confidence: float = 0.50,
        maker_fee: float = 0.0002,
        slippage: float = 0.0002,
        funding_rate: float = 0.0001,
        cost_buffer: float = 1.25,
        tp_pct: float = 0.006,
        sl_pct: float = 0.003,
        limit_offset: float = 0.0002,
        tick_size: float = 0.1,
    ):
        self.min_confidence = float(min_confidence)
        self.maker_fee = float(maker_fee)
        self.slippage = float(slippage)
        self.funding_rate = float(funding_rate)
        self.cost_buffer = float(cost_buffer)
        self.tp_pct = float(tp_pct)
        self.sl_pct = float(sl_pct)
        self.limit_offset = float(limit_offset)
        self.tick_size = float(tick_size)

    def round_tick(self, price: float, side: str = "buy") -> float:
        t = self.tick_size
        if t <= 0:
            return float(price)
        if side == "buy":
            return float(np.floor(price / t + 1e-12) * t)
        return float(np.ceil(price / t - 1e-12) * t)

    def estimate_cost(self) -> float:
        funding_part = abs(self.funding_rate) / 12.0
        return 2.0 * self.maker_fee + 2.0 * self.slippage + funding_part

    def decide(
        self,
        proba: Dict[str, float],
        last_close: float,
        realized_vol: Optional[float] = None,
        expected_move: Optional[float] = None,
    ) -> SignalDecision:
        p_up = float(proba.get("UP", proba.get(2, 0.0)))
        p_down = float(proba.get("DOWN", proba.get(0, 0.0)))
        p_neu = float(proba.get("NEUTRAL", proba.get(1, 0.0)))
        conf = max(p_up, p_down, p_neu)

        if p_up >= p_down and p_up >= p_neu:
            pred_dir = "UP"
        elif p_down >= p_up and p_down >= p_neu:
            pred_dir = "DOWN"
        else:
            pred_dir = "NEUTRAL"

        def _skip(reason: str, exp: float = 0.0, thr: float = 0.0) -> SignalDecision:
            return SignalDecision(
                action="SKIP", side="", confidence=conf, expected_move=exp,
                cost_threshold=thr, limit_price=0.0, take_profit=0.0, stop_loss=0.0,
                reason=reason, pred_dir=pred_dir,
            )

        if pred_dir == "NEUTRAL":
            return _skip("预测为震荡 NEUTRAL，不开仓")
        if conf < self.min_confidence:
            return _skip(f"置信度 {conf*100:.1f}% < 门槛 {self.min_confidence*100:.0f}%")

        vol = float(realized_vol) if realized_vol is not None else 0.002
        exp = float(expected_move) if expected_move is not None else float(np.clip(vol * 1.2, 0.0004, 0.004))
        conf_scale = float(np.clip((conf - 0.40) / 0.45, 0.3, 1.1))
        adj_exp = abs(exp) * conf_scale
        cost = self.estimate_cost()
        threshold = cost * self.cost_buffer
        if adj_exp < threshold:
            return _skip(
                f"预期 {adj_exp*10000:.1f}bps 未覆盖成本门槛 {threshold*10000:.1f}bps",
                exp=adj_exp, thr=threshold,
            )

        if pred_dir == "UP":
            side, action = "buy", "LONG"
            limit_px = self.round_tick(last_close * (1.0 - self.limit_offset), "buy")
            tp = self.round_tick(limit_px * (1.0 + self.tp_pct), "sell")
            sl = self.round_tick(limit_px * (1.0 - self.sl_pct), "sell")
        else:
            side, action = "sell", "SHORT"
            limit_px = self.round_tick(last_close * (1.0 + self.limit_offset), "sell")
            tp = self.round_tick(limit_px * (1.0 - self.tp_pct), "buy")
            sl = self.round_tick(limit_px * (1.0 + self.sl_pct), "buy")

        return SignalDecision(
            action=action, side=side, confidence=conf, expected_move=adj_exp,
            cost_threshold=threshold, limit_price=limit_px, take_profit=tp, stop_loss=sl,
            reason="通过置信度与成本过滤，可挂限价单", pred_dir=pred_dir,
        )
