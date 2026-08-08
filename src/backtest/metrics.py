"""回测绩效指标（不做人为截断）。"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


class PerformanceMetrics:
    @staticmethod
    def calculate_all(
        equity_curve: pd.Series,
        trades: List[Dict[str, Any]],
        timeframe: str = "5m",
    ) -> Dict[str, Any]:
        equity_curve = pd.Series(equity_curve).astype(float).reset_index(drop=True)
        if len(equity_curve) < 2:
            return {
                "total_return_pct": 0.0,
                "annualized_return_pct": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "max_drawdown_pct": 0.0,
                "total_trades": 0,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "avg_trade_pnl": 0.0,
                "final_capital": float(equity_curve.iloc[-1]) if len(equity_curve) else 0.0,
            }

        bars_per_day = {"1m": 1440, "5m": 288, "15m": 96, "1H": 24, "4H": 6, "1D": 1}.get(
            timeframe, 288
        )
        bars_per_year = bars_per_day * 365

        initial = float(equity_curve.iloc[0])
        final_cap = float(equity_curve.iloc[-1])
        if initial <= 0:
            total_return = 0.0
        else:
            total_return = final_cap / initial - 1.0

        n_bars = max(len(equity_curve) - 1, 1)
        years = n_bars / float(bars_per_year)
        if years > 1e-8 and final_cap > 0 and initial > 0:
            annualized_return = (final_cap / initial) ** (1.0 / years) - 1.0
        else:
            annualized_return = 0.0

        ret_series = equity_curve.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        ret_clipped = ret_series.clip(-0.5, 0.5)
        mean_ret = float(ret_clipped.mean()) if len(ret_clipped) else 0.0
        std_ret = float(ret_clipped.std()) if len(ret_clipped) else 0.0

        rf_per_bar = (1.0 + 0.02) ** (1.0 / bars_per_year) - 1.0
        if std_ret > 1e-12:
            sharpe_ratio = float(np.sqrt(bars_per_year) * (mean_ret - rf_per_bar) / std_ret)
        else:
            sharpe_ratio = 0.0

        downside = ret_clipped[ret_clipped < rf_per_bar] - rf_per_bar
        if len(downside) > 0:
            downside_std = float(np.sqrt(np.mean(np.square(downside))))
        else:
            downside_std = 0.0
        if downside_std > 1e-12:
            sortino_ratio = float(np.sqrt(bars_per_year) * (mean_ret - rf_per_bar) / downside_std)
        else:
            sortino_ratio = 0.0

        cum_max = equity_curve.cummax()
        drawdowns = (equity_curve - cum_max) / (cum_max + 1e-9)
        max_drawdown = float(drawdowns.min())

        closed = [t for t in trades if str(t.get("type", "")).startswith("CLOSE_")]
        total_trades = len(closed)
        if total_trades > 0:
            pnls = [float(t.get("pnl", 0.0)) for t in closed]
            profits = [p for p in pnls if p > 0]
            losses = [p for p in pnls if p <= 0]
            win_rate = len(profits) / float(total_trades)
            total_profit = sum(profits)
            total_loss = abs(sum(losses))
            profit_factor = total_profit / (total_loss + 1e-12)
            avg_trade_pnl = sum(pnls) / float(total_trades)
        else:
            win_rate = 0.0
            profit_factor = 0.0
            avg_trade_pnl = 0.0

        return {
            "total_return_pct": round(total_return * 100.0, 2),
            "annualized_return_pct": round(annualized_return * 100.0, 2),
            "sharpe_ratio": round(sharpe_ratio, 2),
            "sortino_ratio": round(sortino_ratio, 2),
            "max_drawdown_pct": round(max_drawdown * 100.0, 2),
            "total_trades": total_trades,
            "win_rate_pct": round(win_rate * 100.0, 2),
            "profit_factor": round(profit_factor, 2),
            "avg_trade_pnl": round(avg_trade_pnl, 2),
            "final_capital": round(final_cap, 2),
        }
