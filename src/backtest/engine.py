"""
BTC-USDT-SWAP 永续合约回测引擎（保守、可审计）

修复点：
1. 保证金占用：开仓锁定 margin，平仓释放；禁止「只扣手续费却按全名义复利」
2. 信号延迟 1 根：用上一根信号，在本根 open 成交（避免同根 close 偷看）
3. 止盈止损：仅当 high/low 触及才触发；开盘跳空按更差价格成交
4. 手续费：吃单 taker / 挂单 maker 分开；信号市价单 = taker，止盈限价假设 = maker
5. 资金费率：若有 funding_rate 列，按 UTC 0/8/16 点结算
6. 权益归零则停止；可选固定名义仓位抑制爆炸复利
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.backtest.metrics import PerformanceMetrics
from src.config import get_config


class BacktestEngine:
    def __init__(self, config=None):
        self.config = config or get_config()
        cfg = self.config.get_section("backtest")

        self.initial_capital = float(cfg.get("initial_capital", 10000.0))
        self.taker_fee = float(cfg.get("taker_fee_rate", 0.0004))   # 吃单 0.04%
        self.maker_fee = float(cfg.get("maker_fee_rate", 0.0002))   # 挂单 0.02%
        self.slippage = float(cfg.get("slippage_rate", 0.0002))
        self.leverage = max(1.0, float(cfg.get("leverage", 2.0)))
        self.pos_ratio = float(cfg.get("position_size_ratio", 0.25))
        self.sl_pct = float(cfg.get("stop_loss_pct", 0.005))
        self.tp_pct = float(cfg.get("take_profit_pct", 0.012))
        # True: 按当前权益复利；False: 始终按 initial * ratio * lev 固定名义
        self.compound = bool(cfg.get("compound", True))
        self.use_funding = bool(cfg.get("use_funding", True))
        self.signal_lag = int(cfg.get("signal_lag", 1))  # 至少 1
        self.max_notional_mult = float(cfg.get("max_notional_mult", 3.0))

    def run(self, df: pd.DataFrame, predictions: np.ndarray) -> Dict[str, Any]:
        df_bt = df.copy().reset_index(drop=True)
        n = len(df_bt)
        preds = np.asarray(predictions).reshape(-1)
        if n != len(preds):
            raise ValueError(f"行情长度({n})与预测序列({len(preds)})不匹配")

        for col in ("open", "high", "low", "close"):
            if col not in df_bt.columns:
                raise ValueError(f"回测数据缺少列: {col}")

        signals = self._to_signals(preds)
        lag = max(1, self.signal_lag)
        exec_sig = np.zeros(n, dtype=int)
        if n > lag:
            exec_sig[lag:] = signals[:-lag]

        fr_col = None
        if self.use_funding:
            if "funding_rate_raw" in df_bt.columns:
                fr_col = "funding_rate_raw"
            elif "funding_rate" in df_bt.columns:
                fr_col = "funding_rate"
        if fr_col:
            fr = pd.to_numeric(df_bt[fr_col], errors="coerce").fillna(0.0).values
            if np.nanmedian(np.abs(fr)) > 0.01:
                fr = np.zeros(n)
                has_funding = False
            else:
                has_funding = True
        else:
            fr = np.zeros(n)
            has_funding = False

        timestamps = pd.to_datetime(df_bt["timestamp"])

        free_cash = float(self.initial_capital)
        position = 0
        entry_price = 0.0
        pos_size = 0.0
        margin_locked = 0.0

        equity_series = np.zeros(n)
        trades: List[Dict[str, Any]] = []
        funding_paid_total = 0.0
        fees_paid_total = 0.0
        last_funding_slot: Optional[pd.Timestamp] = None

        def mark_equity(px: float) -> float:
            if position == 0:
                return free_cash
            if position == 1:
                upnl = (px - entry_price) * pos_size
            else:
                upnl = (entry_price - px) * pos_size
            return free_cash + margin_locked + upnl

        def close_pos(exit_px: float, ts, reason: str, fee_rate: float) -> None:
            nonlocal free_cash, position, entry_price, pos_size, margin_locked, fees_paid_total
            if position == 0:
                return
            if position == 1:
                raw = (exit_px - entry_price) * pos_size
            else:
                raw = (entry_price - exit_px) * pos_size
            notional_exit = exit_px * pos_size
            fee = notional_exit * fee_rate
            fees_paid_total += fee
            free_cash += margin_locked + raw - fee
            trades.append({
                "timestamp": ts,
                "type": f"CLOSE_{reason}",
                "position": position,
                "entry_price": round(entry_price, 4),
                "exit_price": round(exit_px, 4),
                "pnl": round(raw - fee, 4),
                "fee": round(fee, 4),
                "cash_after": round(free_cash, 4),
            })
            position = 0
            entry_price = 0.0
            pos_size = 0.0
            margin_locked = 0.0

        def open_pos(side: int, px: float, ts, equity_now: float) -> None:
            nonlocal free_cash, position, entry_price, pos_size, margin_locked, fees_paid_total
            if side == 0 or free_cash <= 1.0:
                return
            if self.compound:
                base = max(equity_now, 0.0)
            else:
                base = self.initial_capital
            notional = base * self.pos_ratio * self.leverage
            max_notional = free_cash * self.leverage * 0.95
            notional = min(notional, max_notional)
            if notional < 10.0:
                return
            margin = notional / self.leverage
            fee = notional * self.taker_fee
            if margin + fee > free_cash:
                notional = (free_cash / (1.0 / self.leverage + self.taker_fee)) * 0.95
                margin = notional / self.leverage
                fee = notional * self.taker_fee
            if notional < 10.0 or margin + fee > free_cash:
                return
            size = notional / px
            free_cash -= margin + fee
            fees_paid_total += fee
            position = side
            entry_price = px
            pos_size = size
            margin_locked = margin
            trades.append({
                "timestamp": ts,
                "type": "OPEN_LONG" if side == 1 else "OPEN_SHORT",
                "position": side,
                "entry_price": round(px, 4),
                "exit_price": None,
                "pnl": 0.0,
                "fee": round(fee, 4),
                "cash_after": round(free_cash, 4),
            })

        for i in range(n):
            o = float(df_bt.at[i, "open"])
            h = float(df_bt.at[i, "high"])
            l = float(df_bt.at[i, "low"])
            c = float(df_bt.at[i, "close"])
            ts = timestamps.iloc[i]

            if position != 0 and has_funding:
                slot = ts.floor("8h")
                if last_funding_slot is None or slot > last_funding_slot:
                    rate = float(fr[i])
                    if abs(rate) > 0:
                        payment = pos_size * c * rate * position
                        free_cash -= payment
                        funding_paid_total += payment
                    last_funding_slot = slot

            if position != 0:
                if position == 1:
                    sl_px = entry_price * (1.0 - self.sl_pct)
                    tp_px = entry_price * (1.0 + self.tp_pct)
                    if o <= sl_px:
                        fill = o * (1.0 - self.slippage)
                        close_pos(fill, ts, "STOP_GAP", self.taker_fee)
                    elif l <= sl_px:
                        fill = sl_px * (1.0 - self.slippage)
                        close_pos(fill, ts, "STOP_LOSS", self.taker_fee)
                    elif o >= tp_px:
                        fill = o * (1.0 - self.slippage * 0.5)
                        close_pos(fill, ts, "TAKE_GAP", self.maker_fee)
                    elif h >= tp_px:
                        fill = tp_px
                        close_pos(fill, ts, "TAKE_PROFIT", self.maker_fee)
                else:
                    sl_px = entry_price * (1.0 + self.sl_pct)
                    tp_px = entry_price * (1.0 - self.tp_pct)
                    if o >= sl_px:
                        fill = o * (1.0 + self.slippage)
                        close_pos(fill, ts, "STOP_GAP", self.taker_fee)
                    elif h >= sl_px:
                        fill = sl_px * (1.0 + self.slippage)
                        close_pos(fill, ts, "STOP_LOSS", self.taker_fee)
                    elif o <= tp_px:
                        fill = o * (1.0 + self.slippage * 0.5)
                        close_pos(fill, ts, "TAKE_GAP", self.maker_fee)
                    elif l <= tp_px:
                        fill = tp_px
                        close_pos(fill, ts, "TAKE_PROFIT", self.maker_fee)

            target = int(exec_sig[i])
            if target != position:
                if position != 0:
                    fill = o * (1.0 - self.slippage if position == 1 else 1.0 + self.slippage)
                    close_pos(fill, ts, "SIGNAL", self.taker_fee)
                if target != 0:
                    eq = mark_equity(o)
                    if eq > 1.0:
                        fill = o * (1.0 + self.slippage if target == 1 else 1.0 - self.slippage)
                        open_pos(target, fill, ts, eq)

            eq_close = mark_equity(c)
            if position != 0 and eq_close <= 0:
                fill = c
                close_pos(fill, ts, "LIQUIDATION", self.taker_fee)
                free_cash = max(free_cash, 0.0)
                eq_close = free_cash
            equity_series[i] = max(eq_close, 0.0)

            if equity_series[i] <= 1.0 and i < n - 1:
                equity_series[i:] = equity_series[i]
                break

        equity_df = pd.DataFrame({
            "timestamp": timestamps,
            "equity": equity_series,
            "close": df_bt["close"].values,
            "signal": exec_sig,
            "raw_signal": signals,
        })
        trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
            columns=["timestamp", "type", "position", "entry_price", "exit_price", "pnl", "fee", "cash_after"]
        )

        metrics = PerformanceMetrics.calculate_all(
            equity_df["equity"], trades, timeframe="5m"
        )
        metrics["fees_paid"] = round(fees_paid_total, 2)
        metrics["funding_paid"] = round(funding_paid_total, 2)
        metrics["signal_lag"] = lag
        metrics["taker_fee_rate"] = self.taker_fee
        metrics["maker_fee_rate"] = self.maker_fee
        metrics["compound"] = self.compound
        metrics["note"] = "signal_lag=1; margin locked; funding UTC 8h; no sharpe cap"

        return {
            "metrics": metrics,
            "equity_df": equity_df,
            "trades_df": trades_df,
            "initial_capital": self.initial_capital,
            "final_capital": round(float(equity_series[-1]), 2),
        }

    @staticmethod
    def _to_signals(predictions: np.ndarray) -> np.ndarray:
        signals = np.zeros(len(predictions), dtype=int)
        for i, val in enumerate(predictions):
            try:
                v = float(val)
            except (TypeError, ValueError):
                signals[i] = 0
                continue
            if v == 2 or (v not in (0, 1, 2) and v > 0.0008):
                signals[i] = 1
            elif v == 0 or (v not in (0, 1, 2) and v < -0.0008):
                signals[i] = -1
            else:
                signals[i] = 0
        return signals
