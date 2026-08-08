"""
BTC-USDT-SWAP backtest engine (conservative).
Bar order: open signals -> intrabar SL/TP/liq -> close MTM; end forced flat.
Default: hold until SL/TP (no neutral churn); entry needs consecutive confirms.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.backtest.metrics import PerformanceMetrics
from src.config import get_config


def round_up_tick(price: float, tick_size: float) -> float:
    if tick_size <= 0:
        raise ValueError("tick_size must be > 0")
    return math.ceil(price / tick_size - 1e-12) * tick_size


def round_down_tick(price: float, tick_size: float) -> float:
    if tick_size <= 0:
        raise ValueError("tick_size must be > 0")
    return math.floor(price / tick_size + 1e-12) * tick_size


class BacktestEngine:
    FUNDING_HOURS_UTC = (0, 8, 16)

    def __init__(self, config=None):
        self.config = config or get_config()
        cfg = self.config.get_section("backtest")
        self.initial_capital = float(cfg.get("initial_capital", 10000.0))
        self.taker_fee = float(cfg.get("taker_fee_rate", 0.0004))
        self.maker_fee = float(cfg.get("maker_fee_rate", 0.0002))
        self.slippage = float(cfg.get("slippage_rate", 0.0002))
        self.market_slippage_rate = float(cfg.get("market_slippage_rate", self.slippage))
        self.leverage = max(1.0, float(cfg.get("leverage", 2.0)))
        self.pos_ratio = float(cfg.get("position_size_ratio", 0.15))
        self.sl_pct = float(cfg.get("stop_loss_pct", 0.008))
        self.tp_pct = float(cfg.get("take_profit_pct", 0.016))
        self.compound = bool(cfg.get("compound", False))
        self.use_funding = bool(cfg.get("use_funding", True))
        self.signal_lag = max(1, int(cfg.get("signal_lag", 1)))
        self.min_hold_bars = max(0, int(cfg.get("min_hold_bars", 3)))
        self.entry_confirm_bars = max(1, int(cfg.get("entry_confirm_bars", 2)))
        self.cooldown_bars = max(0, int(cfg.get("cooldown_bars", 6)))
        self.exit_on_neutral = bool(cfg.get("exit_on_neutral", False))
        self.flip_on_opposite = bool(cfg.get("flip_on_opposite", False))
        self.max_notional_mult = float(cfg.get("max_notional_mult", 3.0))
        self.tick_size = float(cfg.get("tick_size", 0.1))
        self.cross_limit_ticks = int(cfg.get("cross_limit_ticks", 2))
        self.signal_order_type = str(cfg.get("signal_order_type", "market")).lower()
        self.tp_fill_buffer_ticks = int(cfg.get("tp_fill_buffer_ticks", 2))
        self.tp_maker_on_touch = bool(cfg.get("tp_maker_on_touch", True))
        self.sl_tp_conflict = str(cfg.get("sl_tp_conflict", "worst_case")).lower()
        self.maintenance_margin_rate = float(cfg.get("maintenance_margin_rate", 0.005))
        self.liquidation_fee_rate = float(cfg.get("liquidation_fee_rate", 0.0005))
        self.max_leverage_cap = float(cfg.get("max_leverage_cap", 5.0))
        if self.leverage > self.max_leverage_cap:
            self.leverage = self.max_leverage_cap

    def signal_fill(self, reference_px: float, side: int) -> Tuple[float, float, str]:
        if side not in (-1, 1):
            raise ValueError("side must be -1 or 1")
        if self.signal_order_type == "market":
            fill = reference_px * (1.0 + self.market_slippage_rate * side)
            return fill, self.taker_fee, "TAKER_MARKET"
        if self.signal_order_type == "marketable_limit":
            offset = self.cross_limit_ticks * self.tick_size
            if side == 1:
                limit_px = round_up_tick(reference_px + offset, self.tick_size)
            else:
                limit_px = round_down_tick(reference_px - offset, self.tick_size)
            return limit_px, self.taker_fee, "TAKER_MARKETABLE_LIMIT"
        raise ValueError(f"unsupported signal_order_type: {self.signal_order_type}")

    def _validate_ohlcv(self, df: pd.DataFrame) -> Dict[str, int]:
        stats = {"ohlc_violations": 0, "nonpositive": 0, "time_issues": 0, "nan_preds": 0}
        o, h, l, c = df["open"].values, df["high"].values, df["low"].values, df["close"].values
        for i in range(len(df)):
            if not all(np.isfinite([o[i], h[i], l[i], c[i]])):
                stats["ohlc_violations"] += 1
                continue
            if min(o[i], h[i], l[i], c[i]) <= 0:
                stats["nonpositive"] += 1
            if h[i] + 1e-9 < max(o[i], c[i]) or l[i] - 1e-9 > min(o[i], c[i]) or h[i] < l[i]:
                stats["ohlc_violations"] += 1
        ts = pd.to_datetime(df["timestamp"], utc=True)
        if not ts.is_unique:
            stats["time_issues"] += int(ts.duplicated().sum())
        if not ts.is_monotonic_increasing:
            stats["time_issues"] += 1
        return stats

    def _funding_settlements_between(self, t0: pd.Timestamp, t1: pd.Timestamp) -> List[pd.Timestamp]:
        if t0.tzinfo is None:
            t0 = t0.tz_localize("UTC")
        else:
            t0 = t0.tz_convert("UTC")
        if t1.tzinfo is None:
            t1 = t1.tz_localize("UTC")
        else:
            t1 = t1.tz_convert("UTC")
        if t1 <= t0:
            return []
        cursor = t0.floor("D")
        out: List[pd.Timestamp] = []
        for _ in range(int((t1 - t0).total_seconds() // 3600) + 48):
            for hour in self.FUNDING_HOURS_UTC:
                st = cursor + pd.Timedelta(hours=hour)
                if t0 < st <= t1:
                    out.append(st)
            cursor = cursor + pd.Timedelta(days=1)
            if cursor > t1 + pd.Timedelta(days=1):
                break
        return out

    def run(self, df: pd.DataFrame, predictions: np.ndarray) -> Dict[str, Any]:
        df_bt = df.copy().reset_index(drop=True)
        n = len(df_bt)
        preds = np.asarray(predictions).reshape(-1)
        if n != len(preds):
            raise ValueError(f"len mismatch bars={n} preds={len(preds)}")
        for col in ("open", "high", "low", "close"):
            if col not in df_bt.columns:
                raise ValueError(f"missing column: {col}")

        data_qc = self._validate_ohlcv(df_bt)
        signals = self._to_signals(preds)
        data_qc["nan_preds"] = int(np.sum(~np.isfinite(np.asarray(preds, dtype=float))))

        lag = self.signal_lag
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
            fr = pd.to_numeric(df_bt[fr_col], errors="coerce").fillna(0.0).values.astype(float)
            has_funding = not (np.nanmedian(np.abs(fr)) > 0.01)
            if not has_funding:
                fr = np.zeros(n)
        else:
            fr = np.zeros(n)
            has_funding = False

        timestamps = pd.to_datetime(df_bt["timestamp"], utc=True)
        free_cash = float(self.initial_capital)
        position = 0
        entry_price = 0.0
        pos_size = 0.0
        margin_locked = 0.0
        entry_fee_acc = 0.0
        funding_on_pos = 0.0
        equity_series = np.zeros(n)
        trades: List[Dict[str, Any]] = []
        funding_paid_total = 0.0
        fees_paid_total = 0.0
        ambiguous_bar_count = 0
        liquidation_count = 0

        def mark_equity(px: float) -> float:
            if position == 0:
                return free_cash
            upnl = (px - entry_price) * pos_size if position == 1 else (entry_price - px) * pos_size
            return free_cash + margin_locked + upnl

        def close_pos(exit_px: float, ts, reason: str, fee_rate: float, extra_fee: float = 0.0) -> None:
            nonlocal free_cash, position, entry_price, pos_size, margin_locked
            nonlocal fees_paid_total, entry_fee_acc, funding_on_pos
            if position == 0:
                return
            raw = (exit_px - entry_price) * pos_size if position == 1 else (entry_price - exit_px) * pos_size
            fee = abs(exit_px * pos_size) * fee_rate + extra_fee
            fees_paid_total += fee
            net = raw - fee - entry_fee_acc - funding_on_pos
            free_cash += margin_locked + raw - fee
            trades.append({
                "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                "type": f"CLOSE_{reason}",
                "position": position,
                "entry_price": round(entry_price, 4),
                "exit_price": round(exit_px, 4),
                "raw_pnl": round(raw, 4),
                "entry_fee": round(entry_fee_acc, 4),
                "exit_fee": round(fee, 4),
                "funding_pnl": round(-funding_on_pos, 4),
                "pnl": round(net, 4),
                "fee": round(fee + entry_fee_acc, 4),
                "cash_after": round(free_cash, 4),
            })
            position = 0
            entry_price = 0.0
            pos_size = 0.0
            margin_locked = 0.0
            entry_fee_acc = 0.0
            funding_on_pos = 0.0

        def open_pos(side: int, px: float, ts, equity_now: float, fee_rate: float, reason: str) -> None:
            nonlocal free_cash, position, entry_price, pos_size, margin_locked
            nonlocal fees_paid_total, entry_fee_acc, funding_on_pos
            if side == 0 or free_cash <= 1.0:
                return
            base = max(equity_now, 0.0) if self.compound else self.initial_capital
            notional = base * self.pos_ratio * self.leverage
            notional = min(notional, free_cash * self.leverage * 0.95, self.initial_capital * self.max_notional_mult)
            if notional < 10.0:
                return
            margin = notional / self.leverage
            fee = notional * fee_rate
            if margin + fee > free_cash:
                notional = free_cash / (1.0 / self.leverage + fee_rate) * 0.95
                margin = notional / self.leverage
                fee = notional * fee_rate
            if notional < 10.0 or margin + fee > free_cash:
                return
            free_cash -= margin + fee
            fees_paid_total += fee
            position = side
            entry_price = px
            pos_size = notional / px
            margin_locked = margin
            entry_fee_acc = fee
            funding_on_pos = 0.0
            trades.append({
                "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                "type": "OPEN_LONG" if side == 1 else "OPEN_SHORT",
                "reason": reason,
                "position": side,
                "entry_price": round(px, 4),
                "exit_price": None,
                "raw_pnl": 0.0,
                "entry_fee": round(fee, 4),
                "exit_fee": 0.0,
                "funding_pnl": 0.0,
                "pnl": 0.0,
                "fee": round(fee, 4),
                "cash_after": round(free_cash, 4),
            })

        def apply_funding(rate: float, mark_px: float) -> None:
            nonlocal free_cash, funding_paid_total, funding_on_pos
            if position == 0 or abs(rate) < 1e-12:
                return
            payment = pos_size * mark_px * rate * position
            free_cash -= payment
            funding_paid_total += payment
            funding_on_pos += payment

        def check_liquidation(o, h, l, ts) -> bool:
            nonlocal liquidation_count
            if position == 0:
                return False
            worst = l if position == 1 else h
            eq = mark_equity(worst)
            notional = abs(worst * pos_size)
            if notional <= 0:
                return False
            if eq <= notional * self.maintenance_margin_rate:
                fee_extra = notional * self.liquidation_fee_rate
                fill = worst * (1.0 - self.market_slippage_rate if position == 1 else 1.0 + self.market_slippage_rate)
                close_pos(fill, ts, "LIQUIDATION", self.taker_fee, extra_fee=fee_extra)
                liquidation_count += 1
                return True
            return False

        def check_sl_tp(o, h, l, ts) -> None:
            nonlocal ambiguous_bar_count
            if position == 0:
                return
            if position == 1:
                sl_px = entry_price * (1.0 - self.sl_pct)
                tp_px = round_up_tick(entry_price * (1.0 + self.tp_pct), self.tick_size)
                tp_confirm = tp_px + self.tp_fill_buffer_ticks * self.tick_size
                hit_sl = (o <= sl_px) or (l <= sl_px)
                hit_tp = (o >= tp_confirm) or (h >= tp_confirm)
                if hit_sl and hit_tp:
                    ambiguous_bar_count += 1
                    if self.sl_tp_conflict == "best_case":
                        hit_sl = False
                    else:
                        hit_tp = False
                if hit_sl:
                    fill = (o if o <= sl_px else sl_px) * (1.0 - self.market_slippage_rate)
                    close_pos(fill, ts, "STOP_GAP" if o <= sl_px else "STOP_LOSS", self.taker_fee)
                    return
                if hit_tp:
                    fee = self.maker_fee if self.tp_maker_on_touch else self.taker_fee
                    fill = max(o, tp_px) if o >= tp_confirm else tp_px
                    close_pos(fill, ts, "TAKE_GAP" if o >= tp_confirm else "TAKE_PROFIT", fee)
            else:
                sl_px = entry_price * (1.0 + self.sl_pct)
                tp_px = round_down_tick(entry_price * (1.0 - self.tp_pct), self.tick_size)
                tp_confirm = tp_px - self.tp_fill_buffer_ticks * self.tick_size
                hit_sl = (o >= sl_px) or (h >= sl_px)
                hit_tp = (o <= tp_confirm) or (l <= tp_confirm)
                if hit_sl and hit_tp:
                    ambiguous_bar_count += 1
                    if self.sl_tp_conflict == "best_case":
                        hit_sl = False
                    else:
                        hit_tp = False
                if hit_sl:
                    fill = (o if o >= sl_px else sl_px) * (1.0 + self.market_slippage_rate)
                    close_pos(fill, ts, "STOP_GAP" if o >= sl_px else "STOP_LOSS", self.taker_fee)
                    return
                if hit_tp:
                    fee = self.maker_fee if self.tp_maker_on_touch else self.taker_fee
                    fill = min(o, tp_px) if o <= tp_confirm else tp_px
                    close_pos(fill, ts, "TAKE_GAP" if o <= tp_confirm else "TAKE_PROFIT", fee)

        # consecutive confirm filter
        raw_exec = exec_sig.copy()
        filtered = np.zeros(n, dtype=int)
        run = 0
        last = 0
        for i in range(n):
            s = int(raw_exec[i])
            if s == 0:
                run = 0
                last = 0
                filtered[i] = 0
            elif s == last:
                run += 1
                filtered[i] = s if run >= self.entry_confirm_bars else 0
            else:
                last = s
                run = 1
                filtered[i] = s if self.entry_confirm_bars <= 1 else 0
        exec_sig = filtered

        bars_in_pos = 0
        cooldown_left = 0

        for i in range(n):
            o = float(df_bt.at[i, "open"])
            h = float(df_bt.at[i, "high"])
            l = float(df_bt.at[i, "low"])
            c = float(df_bt.at[i, "close"])
            ts = timestamps.iloc[i]
            prev_ts = timestamps.iloc[i - 1] if i > 0 else ts - pd.Timedelta(minutes=5)

            if position != 0 and has_funding:
                for _st in self._funding_settlements_between(prev_ts, ts):
                    apply_funding(float(fr[i]), o)

            target = int(exec_sig[i])
            raw_target = int(raw_exec[i])

            if position != 0:
                bars_in_pos += 1
                can_exit_signal = bars_in_pos >= self.min_hold_bars
                if can_exit_signal and self.flip_on_opposite and raw_target == -position:
                    closing_side = -1 if position == 1 else 1
                    fill, fee_rate, liq = self.signal_fill(o, closing_side)
                    close_pos(fill, ts, f"FLIP_{liq}", fee_rate)
                    bars_in_pos = 0
                    cooldown_left = self.cooldown_bars
                elif can_exit_signal and self.exit_on_neutral and raw_target == 0:
                    closing_side = -1 if position == 1 else 1
                    fill, fee_rate, liq = self.signal_fill(o, closing_side)
                    close_pos(fill, ts, f"NEUTRAL_{liq}", fee_rate)
                    bars_in_pos = 0
                    cooldown_left = max(cooldown_left, 1)

            if position == 0 and target != 0 and cooldown_left <= 0 and free_cash > 1.0:
                eq = mark_equity(o)
                if eq > 1.0:
                    fill, fee_rate, liq = self.signal_fill(o, target)
                    open_pos(target, fill, ts, eq, fee_rate=fee_rate, reason=liq)
                    if position != 0:
                        bars_in_pos = 0

            if cooldown_left > 0:
                cooldown_left -= 1

            if position != 0:
                before = position
                if not check_liquidation(o, h, l, ts):
                    check_sl_tp(o, h, l, ts)
                if before != 0 and position == 0:
                    cooldown_left = max(cooldown_left, self.cooldown_bars)
                    bars_in_pos = 0

            eq_close = mark_equity(c)
            if position != 0 and eq_close <= 0:
                close_pos(c, ts, "BANKRUPT", self.taker_fee)
                free_cash = max(free_cash, 0.0)
                eq_close = free_cash
                bars_in_pos = 0
                cooldown_left = self.cooldown_bars
            equity_series[i] = max(eq_close, 0.0)
            if equity_series[i] <= 1.0 and i < n - 1:
                equity_series[i:] = equity_series[i]
                break

        if position != 0:
            final_px = float(df_bt.at[n - 1, "close"])
            closing_side = -1 if position == 1 else 1
            fill, fee_rate, liq = self.signal_fill(final_px, closing_side)
            close_pos(fill, timestamps.iloc[-1], f"END_OF_TEST_{liq}", fee_rate)
            equity_series[-1] = max(free_cash, 0.0)

        ts_out = timestamps.dt.tz_convert(None) if timestamps.dt.tz is not None else timestamps
        equity_df = pd.DataFrame({
            "timestamp": ts_out,
            "equity": equity_series,
            "close": df_bt["close"].values,
            "signal": exec_sig,
            "raw_signal": signals,
        })
        trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
        metrics = PerformanceMetrics.calculate_all(equity_df["equity"], trades, timeframe="5m")
        metrics.update({
            "fees_paid": round(fees_paid_total, 2),
            "funding_paid": round(funding_paid_total, 2),
            "signal_lag": lag,
            "taker_fee_rate": self.taker_fee,
            "maker_fee_rate": self.maker_fee,
            "compound": self.compound,
            "signal_order_type": self.signal_order_type,
            "ambiguous_bar_count": ambiguous_bar_count,
            "liquidation_count": liquidation_count,
            "data_qc": data_qc,
            "note": "hold_until_SLTP; entry needs confirm bars; no neutral churn; funding=UTC 0/8/16",
        })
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
                continue
            if not np.isfinite(v):
                continue
            if v == 2 or (v not in (0, 1, 2) and v > 0.0008):
                signals[i] = 1
            elif v == 0 or (v not in (0, 1, 2) and v < -0.0008):
                signals[i] = -1
        return signals
