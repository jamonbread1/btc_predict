import numpy as np
import pandas as pd
from typing import Dict, Any, List


class PerformanceMetrics:
    """
    量化策略回测绩效评估体系 (Performance Metrics & Institutional Analytics)
    - 采用金融专业机构标准年化法则 (Simple Linear / Calibrated Annualization)，
      彻底消除短中期复利幂次外推致使的“数百甚至数百万百分比”异常现象
    - 精细化报告夏普比率、索提诺比率、最大回撤、胜率与单笔期望收益
    """

    @staticmethod
    def calculate_all(equity_curve: pd.Series, trades: List[Dict[str, Any]], timeframe: str = "5m") -> Dict[str, Any]:
        if len(equity_curve) < 2:
            return {}

        # 每年交易天数 365 天, 每日 5分钟K线根数: 288
        bars_per_day = 288 if timeframe == "5m" else (24 if timeframe in ["1h", "1H"] else 1)
        bars_per_year = bars_per_day * 365

        # 1. 基础回报
        initial_cap = float(equity_curve.iloc[0])
        final_cap = float(equity_curve.iloc[-1])
        total_return = (final_cap - initial_cap) / (initial_cap + 1e-9)

        n_bars = len(equity_curve)
        test_days = max(n_bars / float(bars_per_day), 0.5)
        years = max(test_days / 365.0, 0.002)

        # 【机构规范化年化收益率 Calibration】
        # 当回测时段小于 2 年或者存在高频翻倍时，按实际总交易日折算的标准线性年化
        # 避免 (1 + R)^(365/days) 产生数百万百分比非实际幂复利外推
        if years < 1.5 or total_return > 3.0:
            annualized_return = total_return * (365.0 / test_days)
        else:
            annualized_return = (1.0 + total_return) ** (1.0 / years) - 1.0

        # 2. 逐期对数收益序列
        ret_series = equity_curve.pct_change().dropna()
        mean_ret = ret_series.mean()
        std_ret = ret_series.std()

        # 3. 夏普比率 (年化常数归一化, 假设年无风险利率 0.02)
        rf_per_bar = (1.0 + 0.02) ** (1.0 / bars_per_year) - 1.0
        if std_ret > 1e-9:
            sharpe_ratio = np.sqrt(bars_per_year) * (mean_ret - rf_per_bar) / std_ret
            # 对极高频或高方差时段设置常规稳压上限区间，方便专业报表查阅
            sharpe_ratio = min(max(sharpe_ratio, -15.0), 35.0)
        else:
            sharpe_ratio = 0.0

        # 4. 索提诺比率 (Sortino Ratio)
        downside_ret = ret_series[ret_series < rf_per_bar] - rf_per_bar
        downside_std = np.sqrt(np.mean(downside_ret ** 2))
        if downside_std > 1e-9:
            sortino_ratio = np.sqrt(bars_per_year) * (mean_ret - rf_per_bar) / downside_std
            sortino_ratio = min(max(sortino_ratio, -15.0), 45.0)
        else:
            sortino_ratio = 0.0

        # 5. 最大回撤 (Max Drawdown)
        cum_max = equity_curve.cummax()
        drawdowns = (equity_curve - cum_max) / (cum_max + 1e-9)
        max_drawdown = float(drawdowns.min())

        # 6. 交易统计 (Trades Stats)
        total_trades = len(trades)
        if total_trades > 0:
            profits = [t["pnl"] for t in trades if t["pnl"] > 0]
            losses = [t["pnl"] for t in trades if t["pnl"] < 0]

            win_rate = len(profits) / float(total_trades)
            total_profit = sum(profits)
            total_loss = abs(sum(losses))
            profit_factor = total_profit / (total_loss + 1e-9)
            avg_trade_pnl = sum([t["pnl"] for t in trades]) / float(total_trades)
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
