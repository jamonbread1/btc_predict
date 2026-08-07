import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from src.config import get_config
from src.backtest.metrics import PerformanceMetrics


class BacktestEngine:
    """
    BTC-USDT-SWAP 永续合约事件/矢量驱动回测引擎 (Perpetual Swap Backtest Engine)
    严格执行无未来预测时间轴、支持做多与做空双向仓位、杠杆计算、滑点、手续费及止损止盈。
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self.bt_cfg = self.config.get_section("backtest")
        self.initial_capital = float(self.bt_cfg.get("initial_capital", 10000.0))
        self.fee_rate = float(self.bt_cfg.get("taker_fee_rate", 0.0004))
        self.slippage = float(self.bt_cfg.get("slippage_rate", 0.0002))
        self.leverage = float(self.bt_cfg.get("leverage", 2.0))
        self.pos_ratio = float(self.bt_cfg.get("position_size_ratio", 0.5))
        self.sl_pct = float(self.bt_cfg.get("stop_loss_pct", 0.005))
        self.tp_pct = float(self.bt_cfg.get("take_profit_pct", 0.012))

    def run(self, df: pd.DataFrame, predictions: np.ndarray) -> Dict[str, Any]:
        """
        运行策略模拟回测
        :param df: 测试集 DataFrame (需包含 timestamp, open, high, low, close)
        :param predictions: 模型预测标签矩阵或收益率
                            (分类标签: 2 = 做多, 0 = 做空, 1 = 震荡/平仓)
        """
        df_bt = df.copy().reset_index(drop=True)
        n = len(df_bt)
        if n != len(predictions):
            raise ValueError(f"行情长度({n})与预测结果序列({len(predictions)})不匹配!")

        # 预测信号标准化: 2 -> +1 (做多), 0 -> -1 (做空), 1 -> 0 (中性)
        signals = np.zeros(n, dtype=int)
        for i in range(n):
            val = predictions[i]
            if val == 2 or val > 0.0008:
                signals[i] = 1
            elif val == 0 or val < -0.0008:
                signals[i] = -1
            else:
                signals[i] = 0

        cash = self.initial_capital
        position = 0          # +1 多头, -1 空头, 0 空仓
        entry_price = 0.0     # 开仓价
        pos_size = 0.0        # BTC 张数 / 个数
        equity_series = np.zeros(n)
        trades: List[Dict[str, Any]] = []

        for i in range(n):
            curr_bar = df_bt.iloc[i]
            open_p = curr_bar["open"]
            high_p = curr_bar["high"]
            low_p = curr_bar["low"]
            close_p = curr_bar["close"]
            ts = curr_bar["timestamp"]

            # 1. 检查是否存在已有持仓的日内止损与止盈触动
            if position != 0:
                closed_by_sl_tp = False
                exit_price = 0.0
                reason = ""

                if position == 1:
                    # 做多持仓: 检查最高价是否触及止盈, 最低价是否触及止损
                    if low_p <= entry_price * (1.0 - self.sl_pct):
                        exit_price = entry_price * (1.0 - self.sl_pct)
                        reason = "STOP_LOSS"
                        closed_by_sl_tp = True
                    elif high_p >= entry_price * (1.0 + self.tp_pct):
                        exit_price = entry_price * (1.0 + self.tp_pct)
                        reason = "TAKE_PROFIT"
                        closed_by_sl_tp = True

                elif position == -1:
                    # 做空持仓: 检查最高价是否触碰空仓止损, 最低价是否触及止盈
                    if high_p >= entry_price * (1.0 + self.sl_pct):
                        exit_price = entry_price * (1.0 + self.sl_pct)
                        reason = "STOP_LOSS"
                        closed_by_sl_tp = True
                    elif low_p <= entry_price * (1.0 - self.tp_pct):
                        exit_price = entry_price * (1.0 - self.tp_pct)
                        reason = "TAKE_PROFIT"
                        closed_by_sl_tp = True

                if closed_by_sl_tp:
                    pnl = self._close_position(position, entry_price, exit_price, pos_size)
                    cash += pnl
                    trades.append({
                        "timestamp": ts,
                        "type": "CLOSE_" + reason,
                        "position": position,
                        "entry_price": round(entry_price, 2),
                        "exit_price": round(exit_price, 2),
                        "pnl": round(pnl, 2),
                        "cash_after": round(cash, 2)
                    })
                    position = 0
                    pos_size = 0.0

            # 2. 检查策略产生的最新开仓/换仓信号
            target_pos = signals[i]
            if target_pos != position:
                # 若前手存在未平头寸，先以收盘价或当前合理开办价格出清
                if position != 0:
                    exit_price = close_p * (1.0 - self.slippage if position == 1 else 1.0 + self.slippage)
                    pnl = self._close_position(position, entry_price, exit_price, pos_size)
                    cash += pnl
                    trades.append({
                        "timestamp": ts,
                        "type": "CLOSE_SIGNAL",
                        "position": position,
                        "entry_price": round(entry_price, 2),
                        "exit_price": round(exit_price, 2),
                        "pnl": round(pnl, 2),
                        "cash_after": round(cash, 2)
                    })
                    position = 0
                    pos_size = 0.0

                # 建立新头寸 (做多或做空)
                if target_pos != 0 and cash > 10.0:
                    position = target_pos
                    # 计算带有杠杆的开仓数量
                    exec_price = close_p * (1.0 + self.slippage if position == 1 else 1.0 - self.slippage)
                    allocated_cash = cash * self.pos_ratio * self.leverage
                    pos_size = allocated_cash / exec_price
                    # 扣除成交费
                    fee = allocated_cash * self.fee_rate
                    cash -= fee
                    entry_price = exec_price

            # 3. 计算本 K线终期的资产净值
            if position == 1:
                floating_pnl = (close_p - entry_price) * pos_size
            elif position == -1:
                floating_pnl = (entry_price - close_p) * pos_size
            else:
                floating_pnl = 0.0

            equity_series[i] = cash + floating_pnl

        # 构建资产曲线 Series
        equity_df = pd.DataFrame({
            "timestamp": df_bt["timestamp"],
            "equity": equity_series,
            "close": df_bt["close"],
            "signal": signals
        })
        trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(columns=["timestamp", "type", "position", "entry_price", "exit_price", "pnl", "cash_after"])

        metrics = PerformanceMetrics.calculate_all(equity_df["equity"], trades, timeframe="5m")

        return {
            "metrics": metrics,
            "equity_df": equity_df,
            "trades_df": trades_df,
            "initial_capital": self.initial_capital,
            "final_capital": round(equity_series[-1], 2)
        }

    def _close_position(self, position: int, entry_price: float, exit_price: float, pos_size: float) -> float:
        """
        计算做多/做空头寸结算盈亏扣去 Taker 手续费
        """
        if position == 1:
            raw_pnl = (exit_price - entry_price) * pos_size
        else:
            raw_pnl = (entry_price - exit_price) * pos_size

        fee = (exit_price * pos_size) * self.fee_rate
        return raw_pnl - fee
