"""
回测引擎：逐 bar 调用 SignalEngine，与实盘同一决策链。
signal_lag=1：t 收盘后决策，下一根 open 近似成交；TP/SL 用下一根 high/low 检查。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.core.signal_engine import SignalEngine


@dataclass
class BacktestResult:
    final_equity: float
    total_return: float
    sharpe: float
    max_drawdown: float
    n_trades: int
    win_rate: float
    trades: List[Dict[str, Any]] = field(default_factory=list)
    equity_curve: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["trades"] = self.trades[:200]
        d["n_trades_shown"] = min(200, len(self.trades))
        return d


class BacktestEngine:
    def __init__(
        self,
        signal: SignalEngine,
        initial_capital: float = 10000.0,
        fee: float = 0.0002,
        slippage: float = 0.0002,
        leverage: float = 2.0,
        position_pct: float = 0.10,
    ):
        self.signal = signal
        self.initial_capital = float(initial_capital)
        self.fee = float(fee)
        self.slippage = float(slippage)
        self.leverage = float(leverage)
        self.position_pct = float(position_pct)

    def run(
        self,
        df: pd.DataFrame,
        proba_rows: List[Dict[str, float]],
    ) -> BacktestResult:
        cash = self.initial_capital
        pos = 0
        entry = 0.0
        tp = 0.0
        sl = 0.0
        equity: List[Dict[str, Any]] = []
        trades: List[Dict[str, Any]] = []
        peak = cash
        max_dd = 0.0
        n = len(df)

        for i in range(n - 1):
            row = df.iloc[i]
            nxt = df.iloc[i + 1]
            proba = proba_rows[i] if i < len(proba_rows) else {"UP": 0.34, "DOWN": 0.33, "NEUTRAL": 0.33}
            last_close = float(row["close"])
            rv = 0.002
            if "realized_vol" in df.columns and pd.notna(row.get("realized_vol")):
                rv = float(row["realized_vol"])

            if pos != 0:
                hi, lo = float(nxt["high"]), float(nxt["low"])
                exit_px = float(nxt["close"])
                hit = "time"
                if pos > 0:
                    if lo <= sl:
                        exit_px, hit = sl, "sl"
                    elif hi >= tp:
                        exit_px, hit = tp, "tp"
                else:
                    if hi >= sl:
                        exit_px, hit = sl, "sl"
                    elif lo <= tp:
                        exit_px, hit = tp, "tp"
                raw = pos * (exit_px - entry) / max(entry, 1e-12)
                cost = 2.0 * (self.fee + self.slippage)
                pnl = raw - cost
                cash *= 1.0 + pnl * self.leverage * self.position_pct
                trades[-1].update(
                    {
                        "exit": round(exit_px, 2),
                        "pnl": round(pnl, 6),
                        "hit": hit,
                        "exit_i": i + 1,
                    }
                )
                pos = 0

            if pos == 0:
                d = self.signal.decide(proba, last_close=last_close, realized_vol=rv)
                if d.action in ("LONG", "SHORT"):
                    slip = self.slippage if d.action == "LONG" else -self.slippage
                    entry = float(nxt["open"]) * (1.0 + slip)
                    pos = 1 if d.action == "LONG" else -1
                    tp, sl = float(d.take_profit), float(d.stop_loss)
                    trades.append(
                        {
                            "i": i,
                            "action": d.action,
                            "entry": round(entry, 2),
                            "tp": round(tp, 2),
                            "sl": round(sl, 2),
                            "conf": round(d.confidence, 4),
                            "ts": str(row.get("timestamp", "")),
                        }
                    )

            peak = max(peak, cash)
            dd = (peak - cash) / peak if peak > 0 else 0.0
            max_dd = max(max_dd, dd)
            equity.append({"i": i, "equity": round(cash, 4), "pos": pos})

        eq_s = pd.Series([e["equity"] for e in equity])
        rets = eq_s.pct_change().dropna()
        total_ret = cash / self.initial_capital - 1.0
        sharpe = 0.0
        if len(rets) > 2 and float(rets.std()) > 1e-12:
            sharpe = float(rets.mean() / rets.std() * np.sqrt(288 * 365))
        wins = [t for t in trades if t.get("pnl", 0) > 0]
        closed = [t for t in trades if "pnl" in t]
        return BacktestResult(
            final_equity=round(cash, 4),
            total_return=round(total_ret, 6),
            sharpe=round(sharpe, 4),
            max_drawdown=round(max_dd, 6),
            n_trades=len(closed),
            win_rate=round(len(wins) / len(closed), 4) if closed else 0.0,
            trades=trades,
            equity_curve=equity[:: max(1, len(equity) // 500)],
        )
