import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, List, Optional


def plot_live_and_future_candlesticks(
    df_history: pd.DataFrame,
    df_future: pd.DataFrame,
    title: str = "BTC-USDT-SWAP 5分钟实时主力盘面 & OKX 订单流 & 右向 AI 预测走势通道",
    n_hist_bars: int = 180,
) -> go.Figure:
    """
    【高端机构深色量化大屏图表 - 3轴联动系统】:
    - 顶部 (60%): 历史真实 5m K线 + 垂直预测起点标界 + 右端未来 AI 预测蜡烛通道
    - 中部 (22%): OKX 订单流 CVD 累计买卖量差 / RSI 强弱动能
    - 底部 (18%): 真实成交量柱状分布
    """
    df_hist = df_history.copy()
    if "timestamp" in df_hist.columns:
        df_hist = df_hist.drop_duplicates(subset=["timestamp"], keep="last")
        df_hist = df_hist.sort_values("timestamp").reset_index(drop=True)
        # 只保留最近一段「连续」的 5m K 线，避免时间轴断档空白
        ts = pd.to_datetime(df_hist["timestamp"])
        if len(ts) > 2:
            delta_sec = ts.diff().dt.total_seconds().fillna(300)
            # 超过 20 分钟视为断档，从最近一段连续区间截取
            break_idx = (delta_sec > 20 * 60).to_numpy().nonzero()[0]
            if len(break_idx) > 0:
                last_break = int(break_idx[-1])
                df_hist = df_hist.iloc[last_break:].reset_index(drop=True)
        df_hist = df_hist.tail(max(60, int(n_hist_bars))).reset_index(drop=True)
    else:
        df_hist = df_hist.tail(max(60, int(n_hist_bars))).copy()

    has_cvd = "cvd" in df_hist.columns and not (df_hist["cvd"] == 0).all()
    mid_title = "OKX 历史库实录 CVD 累计买卖量差动能波" if has_cvd else "RSI 相对强弱动能"
    
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "实时主盘 5m K线 & 右侧延伸未来 AI 趋势推测",
            mid_title,
            "日内成交量 (Volume) 分布"
        ),
        row_heights=[0.60, 0.22, 0.18]
    )

    # 1. 主区域 - 历史真实 5m K 线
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

    # 2. 右侧预测未来 K 线
    if df_future is not None and not df_future.empty:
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

    # 3. 移动均线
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

    # 4. CVD 或 RSI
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

    # 5. 成交量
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
        title=dict(text=title, font=dict(size=15, color="#E2E8F0")),
        template="plotly_dark",
        paper_bgcolor="rgba(11, 14, 20, 1)",
        plot_bgcolor="rgba(16, 21, 30, 0.95)",
        height=820,
        margin=dict(l=48, r=24, t=60, b=40),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=11, color="#CBD5E1"),
        ),
        hovermode="x unified",
        # 默认框选放大；滚轮缩放；工具栏可切平移
        dragmode="zoom",
        uirevision="btc-live-5m",
    )

    # 主图：底部 rangeslider 可拖选局部放大；仅 5m 连续 K 线
    fig.update_xaxes(
        showgrid=True, gridwidth=1, gridcolor="rgba(255,255,255,0.06)",
        rangeslider=dict(visible=True, thickness=0.06, bgcolor="rgba(20,25,35,0.9)"),
        type="date",
        rangeselector=dict(
            buttons=list([
                dict(count=1, label="1小时", step="hour", stepmode="backward"),
                dict(count=3, label="3小时", step="hour", stepmode="backward"),
                dict(count=6, label="6小时", step="hour", stepmode="backward"),
                dict(count=12, label="12小时", step="hour", stepmode="backward"),
                dict(step="all", label="全部5m"),
            ]),
            bgcolor="rgba(30,35,45,0.9)", activecolor="#3B82F6",
            font=dict(color="#E2E8F0", size=11), x=0, y=1.14,
        ),
        row=1, col=1,
    )
    fig.update_xaxes(
        showgrid=True, gridwidth=1, gridcolor="rgba(255,255,255,0.05)",
        type="date", rangeslider_visible=False, row=2, col=1,
    )
    fig.update_xaxes(
        showgrid=True, gridwidth=1, gridcolor="rgba(255,255,255,0.05)",
        type="date", rangeslider_visible=False, row=3, col=1,
    )
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="rgba(255,255,255,0.05)", fixedrange=False)
    fig.update_layout(
        modebar_add=[
            "zoom", "zoomIn", "zoomOut", "pan", "autoScale", "resetScale",
            "drawline", "drawopenpath", "eraseshape",
        ],
        modebar_remove=["lasso2d", "select2d"],
    )
    fig.layout.xaxis.rangeslider.visible = True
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
            x=df["timestamp"] if "timestamp" in df.columns else df.index,
            y=df["equity"],
            mode="lines",
            name="策略权益",
            line=dict(color="#00C087", width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"] if "timestamp" in df.columns else df.index,
            y=df["buy_hold_equity"],
            mode="lines",
            name="买入持有",
            line=dict(color="#64748B", width=1.5, dash="dash"),
        )
    )

    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(11, 14, 20, 1)",
        plot_bgcolor="rgba(16, 21, 30, 0.9)",
        height=420,
        margin=dict(l=40, r=30, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def plot_feature_importance(df_imp: pd.DataFrame, top_n: int = 15, title: str = "特征重要度 Top") -> go.Figure:
    d = df_imp.head(top_n).copy()
    col_name = "importance" if "importance" in d.columns else d.columns[-1]
    name_col = "feature" if "feature" in d.columns else d.columns[0]
    fig = go.Figure(
        go.Bar(
            x=d[col_name],
            y=d[name_col],
            orientation="h",
            marker_color="#3B82F6",
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(11, 14, 20, 1)",
        plot_bgcolor="rgba(16, 21, 30, 0.9)",
        height=480,
        margin=dict(l=40, r=30, t=60, b=40),
        yaxis=dict(autorange="reversed"),
    )
    return fig
