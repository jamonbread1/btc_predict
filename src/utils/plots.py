import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, List, Optional


def plot_live_and_future_candlesticks(
    df_history: pd.DataFrame,
    df_future: pd.DataFrame,
    title: str = "BTC-USDT-SWAP 实时主 K线 & OKX 订单流 & 右向 AI 预测走势通道"
) -> go.Figure:
    """
    【高端机构深色量化大屏图表 - 3轴联动系统】:
    - 顶部 (60%): 历史真实 5m K线 + 垂直预测起点标界 + 右端未来 AI 预测蜡烛通道
    - 中部 (22%): OKX 订单流 CVD 累计量差 / RSI 强弱动能
    - 底部 (18%): 真实成交量柱状分布
    """
    df_hist = df_history.tail(85).copy()
    
    has_cvd = "cvd" in df_hist.columns and not (df_hist["cvd"] == 0).all()
    mid_title = "OKX 历史库实录 CVD 累计买卖量差动能波" if has_cvd else "RSI 相对强弱动能"
    
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "实时主盘 K线 & 右侧延伸未来 AI 趋势推测 (Predicted Future Trajectory)",
            mid_title,
            "日内成交量 (Volume) 分布"
        ),
        row_heights=[0.60, 0.22, 0.18]
    )

    # 1. 主区域 - 历史真实 K 线 (机构深绿深红配色)
    fig.add_trace(
        go.Candlestick(
            x=df_hist["timestamp"],
            open=df_hist["open"],
            high=df_hist["high"],
            low=df_hist["low"],
            close=df_hist["close"],
            name="真实 5m K线",
            increasing_line_color="#00C087",
            decreasing_line_color="#F6465D",
            increasing_fillcolor="#00C087",
            decreasing_fillcolor="#F6465D"
        ),
        row=1, col=1
    )

    # 2. 右侧末端接驳的预测未来 K 线 (Future Predicted Candlesticks)
    if df_future is not None and not df_future.empty:
        # 为在视觉上将最后真实点与未来连接，在前面追加历史最后一笔的收盘连接
        last_hist_bar = df_hist.iloc[-1]
        conn_row = pd.DataFrame([{
            "timestamp": last_hist_bar["timestamp"],
            "open": last_hist_bar["close"],
            "high": last_hist_bar["close"],
            "low": last_hist_bar["close"],
            "close": last_hist_bar["close"],
            "upper_band": last_hist_bar["close"],
            "lower_band": last_hist_bar["close"],
            "is_future": True,
            "pred_dir": "NEUTRAL",
            "confidence": 0.0
        }])
        full_fut = pd.concat([conn_row, df_future], ignore_index=True)

        # 亮金与电紫高亮未来蜡烛图
        fig.add_trace(
            go.Candlestick(
                x=full_fut["timestamp"],
                open=full_fut["open"],
                high=full_fut["high"],
                low=full_fut["low"],
                close=full_fut["close"],
                name="🔮 未来 AI 预测走势 K线",
                increasing_line_color="#F2C94C",
                decreasing_line_color="#D85888",
                increasing_fillcolor="rgba(242, 201, 76, 0.8)",
                decreasing_fillcolor="rgba(216, 88, 136, 0.8)"
            ),
            row=1, col=1
        )

        # 极限波幅置信通道上界与下界
        fig.add_trace(
            go.Scatter(
                x=full_fut["timestamp"],
                y=full_fut["upper_band"],
                mode="lines",
                name="AI 预测极限阻力上限",
                line=dict(color="#F2994A", width=1.5, dash="dot")
            ),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(
                x=full_fut["timestamp"],
                y=full_fut["lower_band"],
                mode="lines",
                name="AI 预测极限回撤下限",
                line=dict(color="#F2994A", width=1.5, dash="dot"),
                fill="tonexty",
                fillcolor="rgba(242, 201, 76, 0.10)"
            ),
            row=1, col=1
        )

        # 加长显眼的右向预测区域分界垂直光标线
        split_time = last_hist_bar["timestamp"]
        fig.add_vline(
            x=split_time,
            line_dash="dash",
            line_color="rgba(242, 201, 76, 0.7)",
            line_width=2,
            annotation_text="⚡ 此线右侧为未来 AI 预测 K线通道",
            annotation_position="top left",
            annotation_font=dict(size=13, color="#F2C94C"),
            row=1, col=1
        )

    # 3. 移动均线丝带
    for w, c in [(10, "#00BCD4"), (50, "#FF9800")]:
        col_name = f"ema_{w}"
        if col_name in df_hist.columns:
            fig.add_trace(
                go.Scatter(
                    x=df_hist["timestamp"],
                    y=df_hist[col_name],
                    mode="lines",
                    name=f"EMA {w}",
                    line=dict(width=1.5, color=c)
                ),
                row=1, col=1
            )

    # 4. 中幅 CVD 订单流或 RSI
    if has_cvd:
        fig.add_trace(
            go.Scatter(
                x=df_hist["timestamp"],
                y=df_hist["cvd"],
                mode="lines+markers",
                name="CVD 累计量差",
                line=dict(color="#29B6F6", width=2.0),
                marker=dict(size=4)
            ),
            row=2, col=1
        )
        if "cvd_ema_10" in df_hist.columns:
            fig.add_trace(
                go.Scatter(
                    x=df_hist["timestamp"],
                    y=df_hist["cvd_ema_10"],
                    mode="lines",
                    name="CVD 10均线",
                    line=dict(color="#EC407A", width=1.5, dash="dash")
                ),
                row=2, col=1
            )
    else:
        if "rsi" in df_hist.columns:
            fig.add_trace(
                go.Scatter(
                    x=df_hist["timestamp"],
                    y=df_hist["rsi"],
                    mode="lines",
                    name="RSI 动能",
                    line=dict(color="#AB47BC", width=1.8)
                ),
                row=2, col=1
            )
            fig.add_hline(y=70, line_dash="dot", line_color="rgba(255,255,255,0.3)", row=2, col=1)
            fig.add_hline(y=30, line_dash="dot", line_color="rgba(255,255,255,0.3)", row=2, col=1)

    # 5. 底部成交量柱图
    vol_colors = ["#00C087" if c >= o else "#F6465D" for c, o in zip(df_hist["close"], df_hist["open"])]
    fig.add_trace(
        go.Bar(
            x=df_hist["timestamp"],
            y=df_hist["volume"],
            name="实盘成交量 (张)",
            marker_color=vol_colors
        ),
        row=3, col=1
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color="#E2E8F0")),
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        paper_bgcolor="rgba(11, 14, 20, 1)",
        plot_bgcolor="rgba(16, 21, 30, 0.9)",
        height=720,
        margin=dict(l=40, r=30, t=65, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified"
    )

    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="rgba(255,255,255,0.05)")

    return fig


def plot_candlestick_with_indicators(df: pd.DataFrame, title: str = "BTC-USDT-SWAP 5分钟主盘 K线 & 均线系统") -> go.Figure:
    df_plot = df.tail(300).copy()
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("价格趋势 & EMA 均线", "成交量 (Volume)"),
        row_heights=[0.75, 0.25]
    )

    fig.add_trace(
        go.Candlestick(
            x=df_plot["timestamp"],
            open=df_plot["open"],
            high=df_plot["high"],
            low=df_plot["low"],
            close=df_plot["close"],
            name="OHLCV",
            increasing_line_color="#00C087",
            decreasing_line_color="#F6465D"
        ),
        row=1, col=1
    )

    for w in [10, 20, 50]:
        col_name = f"ema_{w}"
        if col_name in df_plot.columns:
            fig.add_trace(
                go.Scatter(
                    x=df_plot["timestamp"],
                    y=df_plot[col_name],
                    mode="lines",
                    name=f"EMA {w}",
                    line=dict(width=1.5)
                ),
                row=1, col=1
            )

    colors = ["#00C087" if c >= o else "#F6465D" for c, o in zip(df_plot["close"], df_plot["open"])]
    fig.add_trace(
        go.Bar(
            x=df_plot["timestamp"],
            y=df_plot["volume"],
            name="Volume",
            marker_color=colors
        ),
        row=2, col=1
    )

    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        paper_bgcolor="rgba(11, 14, 20, 1)",
        plot_bgcolor="rgba(16, 21, 30, 0.9)",
        height=580,
        margin=dict(l=40, r=30, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    return fig


def plot_equity_curve(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame = None,
    title: str = "BTC-USDT-SWAP 5m 自适应量化组合资产 vs 标的自然持仓对比"
) -> go.Figure:
    df = equity_df.copy()
    initial_cap = df["equity"].iloc[0]

    base_price0 = df["close"].iloc[0]
    df["buy_hold_equity"] = initial_cap * (df["close"] / base_price0)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["equity"],
            mode="lines",
            name="⚡ AI 自适应集成策略组合资产 (Strategy Equity)",
            line=dict(color="#00C087", width=2.8)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["buy_hold_equity"],
            mode="lines",
            name="BTC 标的自然持仓收益 (Buy & Hold)",
            line=dict(color="#F2C94C", width=1.8, dash="dash")
        )
    )

    if "signal" in df.columns:
        long_signals = df[df["signal"] == 1]
        short_signals = df[df["signal"] == -1]

        fig.add_trace(
            go.Scatter(
                x=long_signals["timestamp"],
                y=long_signals["equity"],
                mode="markers",
                name="买多成单 (+1)",
                marker=dict(symbol="triangle-up", color="#00C087", size=10, line=dict(width=1, color="black"))
            )
        )
        fig.add_trace(
            go.Scatter(
                x=short_signals["timestamp"],
                y=short_signals["equity"],
                mode="markers",
                name="开空成单 (-1)",
                marker=dict(symbol="triangle-down", color="#F6465D", size=10, line=dict(width=1, color="black"))
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color="#E2E8F0")),
        xaxis_title="时间轴 (Timestamp)",
        yaxis_title="账户资产 (USDT)",
        template="plotly_dark",
        paper_bgcolor="rgba(11, 14, 20, 1)",
        plot_bgcolor="rgba(16, 21, 30, 0.9)",
        height=500,
        margin=dict(l=40, r=30, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified"
    )

    return fig


def plot_feature_importance(df_imp: pd.DataFrame, top_n: int = 15, title: str = "中高频 Alpha 因子对预测贡献度 TOP 15") -> go.Figure:
    df_top = df_imp.head(top_n).sort_values("importance", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=df_top["importance"],
            y=df_top["feature"],
            orientation="h",
            marker=dict(
                color=df_top["importance"],
                colorscale="Blues",
                line=dict(color="rgba(255,255,255,0.15)", width=1)
            )
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#E2E8F0")),
        xaxis_title="归一化权重 (Importance)",
        yaxis_title="特征名称 (Feature)",
        template="plotly_dark",
        paper_bgcolor="rgba(11, 14, 20, 1)",
        plot_bgcolor="rgba(16, 21, 30, 0.9)",
        height=480,
        margin=dict(l=40, r=30, t=60, b=40)
    )

    return fig
