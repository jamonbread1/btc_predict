import os
import time
import sqlite3
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from html import escape

from src.config import get_config
from src.pipeline.runner import PipelineRunner
from src.data.live_fetcher import LiveCandleFetcher
from src.data.chainlink_fetcher import ChainlinkOracleFetcher
from src.pipeline.future_predictor import FutureTrendPredictor
from src.pipeline.online_tuner import OnlineSelfTuner
from src.features.auditor import FeatureAuditor
from src.trading.okx_trader import OKXPaperTrader
from src.utils.plots import (
    plot_live_and_future_candlesticks,
    plot_candlestick_with_indicators,
    plot_equity_curve,
    plot_feature_importance,
)
from src.data.sample_generator import generate_synthetic_btc_data


def render_plotly(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def render_dataframe(df):
    try:
        st.dataframe(df, width="stretch")
    except TypeError:
        st.dataframe(df, use_container_width=True)


def inject_custom_css():
    st.markdown(
        """
        <style>
        :root {
            --bg: #070A0F;
            --surface: #0D1119;
            --surface-2: #111722;
            --border: #202838;
            --text: #F4F7FB;
            --muted: #8491A5;
            --green: #19C784;
            --red: #F45B69;
            --amber: #F3BA2F;
            --cyan: #48CAE4;
        }
        html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                         BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        .stApp {
            background:
                radial-gradient(circle at 75% -20%, rgba(25, 199, 132, .08), transparent 30%),
                var(--bg);
            color: var(--text);
        }
        .block-container {
            max-width: 1600px;
            padding-top: 1.25rem;
            padding-bottom: 3rem;
        }
        #MainMenu,
        header,
        footer,
        .stAppDeployButton {
            display: none !important;
        }
        [data-testid="stSidebar"] {
            background: #090D14;
            border-right: 1px solid var(--border);
        }
        [data-testid="stSidebar"] .block-container {
            padding: 1.5rem 1rem;
        }
        h1, h2, h3, h4 {
            letter-spacing: -0.025em;
            color: var(--text);
        }
        h3 {
            margin-top: 0;
        }
        p, label, .stCaption {
            color: var(--muted);
        }
        hr {
            border-color: var(--border);
            margin: 1.4rem 0;
        }
        /* 顶部导航 */
        .topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 20px;
            margin-bottom: 1.25rem;
        }
        .brand-row {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .brand-logo {
            width: 38px;
            height: 38px;
            display: grid;
            place-items: center;
            border-radius: 11px;
            color: #06120E;
            background: var(--green);
            font-size: 19px;
            font-weight: 900;
            box-shadow: 0 0 30px rgba(25, 199, 132, .18);
        }
        .brand-name {
            color: var(--text);
            font-size: 18px;
            font-weight: 750;
        }
        .brand-sub {
            color: var(--muted);
            font-size: 12px;
            margin-top: 2px;
        }
        .topbar-status {
            display: flex;
            align-items: center;
            gap: 9px;
            color: var(--muted);
            font-size: 13px;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--green);
            box-shadow: 0 0 12px rgba(25, 199, 132, .8);
        }
        /* 页面标题 */
        .page-heading {
            margin-bottom: 1rem;
        }
        .page-title {
            color: var(--text);
            font-size: 25px;
            line-height: 1.2;
            font-weight: 760;
            letter-spacing: -0.035em;
        }
        .page-subtitle {
            color: var(--muted);
            font-size: 13px;
            margin-top: 5px;
        }
        /* 指标卡 */
        div[data-testid="metric-container"] {
            min-height: 108px;
            padding: 18px;
            border: 1px solid var(--border);
            border-radius: 14px;
            background:
                linear-gradient(145deg, rgba(17, 23, 34, .98), rgba(11, 15, 23, .98));
            box-shadow: none;
        }
        div[data-testid="metric-container"]:hover {
            border-color: #344157;
        }
        div[data-testid="metric-container"] label {
            color: var(--muted) !important;
            font-size: 12px !important;
        }
        div[data-testid="metric-container"] [data-testid="stMetricValue"] {
            color: var(--text);
            font-size: 23px;
            font-weight: 720;
        }
        div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
            font-size: 12px;
        }
        /* 信号条 */
        .signal-strip {
            display: flex;
            justify-content: space-between;

            align-items: center;
            gap: 20px;
            padding: 13px 16px;
            margin-bottom: 1rem;
            border: 1px solid var(--border);
            border-radius: 12px;
            background: var(--surface);
        }
        .signal-left {
            display: flex;
            align-items: center;
            gap: 11px;
        }
        .signal-icon {
            width: 9px;
            height: 9px;
            border-radius: 50%;
        }
        .signal-title {
            color: var(--text);
            font-size: 14px;
            font-weight: 700;
        }
        .signal-meta {
            color: var(--muted);
            font-size: 12px;
            margin-top: 2px;
        }
        .signal-up {
            border-color: rgba(25, 199, 132, .35);
        }
        .signal-up .signal-icon {
            background: var(--green);
            box-shadow: 0 0 12px rgba(25, 199, 132, .8);
        }
        .signal-down {
            border-color: rgba(244, 91, 105, .35);
        }
        .signal-down .signal-icon {
            background: var(--red);
            box-shadow: 0 0 12px rgba(244, 91, 105, .8);
        }
        .signal-neutral {
            border-color: rgba(243, 186, 47, .35);
        }
        .signal-neutral .signal-icon {
            background: var(--amber);
        }
        .signal-score {
            color: var(--text);
            font-size: 14px;
            font-weight: 700;
            white-space: nowrap;
        }
        /* 通用面板 */
        .section-label {
            margin: 1.5rem 0 .75rem;
            color: var(--text);
            font-size: 15px;
            font-weight: 700;
        }
        .panel-title {
            color: var(--text);
            font-size: 14px;
            font-weight: 700;
            margin-bottom: 3px;
        }
        .panel-subtitle {
            color: var(--muted);
            font-size: 12px;
            margin-bottom: 12px;
        }
        .compact-note {
            padding: 11px 13px;
            border: 1px solid var(--border);
            border-radius: 10px;
            background: var(--surface);
            color: var(--muted);
            font-size: 12px;
            line-height: 1.5;
        }
        /* Tab */
        .stTabs [data-baseweb="tab-list"] {
            gap: 4px;
            padding: 4px;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 40px;
            padding: 0 16px;
            border-radius: 8px;
            color: var(--muted);
            font-size: 13px;
            font-weight: 650;
        }
        .stTabs [aria-selected="true"] {
            color: var(--text) !important;
            background: var(--surface-2);
            border: 1px solid #2A3547;
        }
        /* 控件 */
        .stButton > button {
            min-height: 42px;
            border: 1px solid #2A3547;
            border-radius: 10px;
            background: var(--surface-2);
            color: var(--text);
            font-weight: 650;
        }
        .stButton > button:hover {
            border-color: var(--green);
            color: var(--green);
        }
        [data-testid="stExpander"] {
            border: 1px solid var(--border);
            border-radius: 12px;
            background: var(--surface);
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
        }
        @media (max-width: 900px) {
            .topbar,
            .signal-strip {
                align-items: flex-start;
                flex-direction: column;
            }
            .topbar-status {
                display: none;
            }
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_topbar(last_sync=None):
    sync_text = last_sync or "--:--:--"
    st.markdown(
        f"""
        <div class="topbar">
            <div class="brand-row">
                <div class="brand-logo">Q</div>
                <div>
                    <div class="brand-name">Quant Terminal</div>
                    <div class="brand-sub">BTC perpetual intelligence</div>
                </div>
            </div>
            <div class="topbar-status">
                <span class="status-dot"></span>
                <span>OKX Paper</span>
                <span>·</span>
                <span>5m</span>
                <span>·</span>
                <span>Updated {sync_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_heading():
    st.markdown(
        """
        <div class="page-heading">
            <div class="page-title">BTC-USDT-SWAP</div>
            <div class="page-subtitle">
                Live market, AI signal and paper execution
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_signal_strip(pred_dir, pred_conf, premium_bps, trap_reason=""):
    direction_map = {
        "UP": ("signal-up", "Bullish", "Momentum favors buyers"),
        "DOWN": ("signal-down", "Bearish", "Momentum favors sellers"),
        "NEUTRAL": ("signal-neutral", "Neutral", "No clear directional edge"),
    }
    signal_class, title, subtitle = direction_map.get(
        pred_dir,
        direction_map["NEUTRAL"],
    )
    meta = (
        trap_reason
        if trap_reason
        else f"Oracle basis {premium_bps:+.1f} bps · {subtitle}"
    )
    meta_escaped = escape(str(meta))
    st.markdown(
        f"""
        <div class="signal-strip {signal_class}">
            <div class="signal-left">
                <span class="signal-icon"></span>
                <div>
                    <div class="signal-title">{title} signal</div>
                    <div class="signal-meta">{meta_escaped}</div>
                </div>
            </div>
            <div class="signal-score">{float(pred_conf):.1f}% confidence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title, subtitle=None):
    subtitle_html = (
        f'<div class="panel-subtitle">{subtitle}</div>'
        if subtitle
        else ""
    )
    st.markdown(
        f"""
        <div class="panel-title">{title}</div>
        {subtitle_html}
        """,
        unsafe_allow_html=True,
    )


def render_dashboard():
    """
    渲染 BTC-USDT-SWAP 5min 专业量化终端主界面
    """
    st.set_page_config(
        page_title="Quant Terminal",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    db_path = Path("okx_history/bars.db")

    # 会话状态依赖初始化
    if "fetcher" not in st.session_state:
        st.session_state["fetcher"] = LiveCandleFetcher()
    if "future_predictor" not in st.session_state:
        st.session_state["future_predictor"] = FutureTrendPredictor()
    if "tuner" not in st.session_state:
        st.session_state["tuner"] = OnlineSelfTuner(db_path="okx_history/bars.db")
    if "oracle" not in st.session_state:
        st.session_state["oracle"] = ChainlinkOracleFetcher(symbol="BTC/USD", db_path="okx_history/bars.db")
    if "trader" not in st.session_state:
        st.session_state["trader"] = OKXPaperTrader(db_path="okx_history/bars.db")

    render_topbar(
        datetime.now().strftime("%H:%M:%S")
        if st.session_state.get("last_6min_run_ts")
        else None
    )
    render_page_heading()

    with st.sidebar:
        st.markdown("### Workspace")
        st.selectbox(
            "Market",
            ["BTC-USDT-SWAP"],
            disabled=True,
        )
        st.selectbox(
            "Interval",
            ["5m"],
            disabled=True,
        )
        n_future_bars = st.slider(
            "Forecast horizon",
            min_value=3,
            max_value=18,
            value=6,
            step=3,
            format="%d bars",
        )
        st.divider()
        auto_6min_loop = st.toggle(
            "Auto sync",
            value=True,
            help="Refresh market and oracle data every six minutes.",
        )
        # 默认关闭自动交易，防刷新重发
        auto_trade_enabled = st.toggle(
            "Paper trading",
            value=False,
            help="Submit simulated OKX orders from new directional signals.",
        )
        st.divider()
        if db_path.exists():
            st.success("Database connected")
        else:
            st.warning("Database unavailable")
        with st.expander("System details"):
            st.caption(
                "Adaptive ensemble\n\n"
                "LightGBM · XGBoost · CatBoost\n\n"
                "Chainlink oracle · CVD filter · Purged CV"
            )

    # 6 分钟自动调度
    now_ts = int(time.time())
    last_run_ts = st.session_state.get("last_6min_run_ts", 0)
    if auto_6min_loop and (now_ts - last_run_ts >= 360 or last_run_ts == 0):
        try:
            from src.pipeline.live_daemon import LiveDaemon
            daemon = LiveDaemon(interval_seconds=360)
            res_daemon = daemon.run_cycle_once()
            st.session_state["last_6min_run_ts"] = now_ts
            st.session_state["last_daemon_res"] = res_daemon
        except Exception as e:
            st.sidebar.warning(f"Auto sync note: {e}")

    tab_live, tab_control, tab_research = st.tabs([
        "Overview",
        "Automation",
        "Research",
    ])

    # =============================================================
    # TAB 1: Overview (4 关键指标 + 信号条 + 大图 + 紧凑执行台)
    # =============================================================
    with tab_live:
        df_live = st.session_state["fetcher"].update_and_merge_to_local()
        if df_live is None or len(df_live) < 2:
            st.error("Insufficient live candle data.")
            st.stop()

        st.session_state["tuner"].evaluate_all_pending_predictions(df_live)

        last_bar = df_live.iloc[-1]
        last_price = float(last_bar["close"])
        previous_close = float(df_live.iloc[-2]["close"])
        last_ts_val = int(pd.to_datetime(last_bar["timestamp"]).timestamp())
        price_chg = (last_price - previous_close) / (previous_close + 1e-9) * 100.0

        try:
            oracle_df = st.session_state["oracle"].sync_and_store(ref_ts=last_ts_val, ref_price=last_price)
            if oracle_df is not None and not oracle_df.empty:
                oracle_val = float(oracle_df["price"].iloc[0])
            else:
                oracle_val = round(last_price * 0.9998, 2)
            if oracle_val < 1000.0:
                oracle_val = last_price
                premium_bps = 0.0
            else:
                premium_bps = (last_price - oracle_val) / (oracle_val + 1e-9) * 10000.0
                if abs(premium_bps) > 300.0:
                    premium_bps = 0.0
        except Exception:
            oracle_val = round(last_price * 0.9998, 2)
            premium_bps = 2.0

        try:
            future_df = st.session_state["future_predictor"].predict_future_candles(
                df_live, n_future_bars=n_future_bars, auto_warmup=True
            )
        except Exception as e:
            future_df = pd.DataFrame()

        pred_dir = future_df.iloc[0]["pred_dir"] if not future_df.empty else "NEUTRAL"
        pred_conf = future_df.iloc[0]["confidence"] if not future_df.empty else 0.0
        is_bull_trap = bool(future_df.iloc[0].get("is_bull_trap", False)) if not future_df.empty else False
        is_bear_trap = bool(future_df.iloc[0].get("is_bear_trap", False)) if not future_df.empty else False
        trap_reason = str(future_df.iloc[0].get("trap_reason", "")) if not future_df.empty else ""

        has_cvd = "cvd" in df_live.columns and not (df_live["cvd"] == 0).all()
        cvd_str = f"{df_live['cvd'].iloc[-1]:,.1f}" if has_cvd else "Standard"

        trap_text = trap_reason if (is_bull_trap or is_bear_trap) else ""
        render_signal_strip(
            pred_dir=pred_dir,
            pred_conf=pred_conf,
            premium_bps=premium_bps,
            trap_reason=trap_text,
        )

        metric_cols = st.columns(4)
        metric_cols[0].metric(
            "Last price",
            f"${last_price:,.2f}",
            f"{price_chg:+.3f}%",
        )
        metric_cols[1].metric(
            "Oracle",
            f"${oracle_val:,.2f}",
            f"{premium_bps:+.1f} bps",
        )
        metric_cols[2].metric(
            "AI signal",
            pred_dir.title(),
            f"{float(pred_conf):.1f}% confidence",
        )
        metric_cols[3].metric(
            "Order flow",
            cvd_str,
            "CVD",
        )

        st.markdown(
            '<div class="section-label">Market overview</div>',
            unsafe_allow_html=True,
        )

        chart_col, execution_col = st.columns([2.25, 0.75], gap="large")

        with chart_col:
            chart_tabs = st.tabs(["Forecast", "Indicators"])
            with chart_tabs[0]:
                fig_live_fut = plot_live_and_future_candlesticks(df_live, future_df)
                render_plotly(fig_live_fut)
            with chart_tabs[1]:
                fig_indicators = plot_candlestick_with_indicators(df_live)
                render_plotly(fig_indicators)

        with execution_col:
            render_section_title(
                "Paper execution",
                "Simulated OKX orders only",
            )
            if auto_trade_enabled:
                st.success("Automation active")
            else:
                st.info("Automation paused")

            risk_budget = st.number_input(
                "Risk budget",
                min_value=10.0,
                max_value=1000.0,
                value=100.0,
                step=10.0,
                format="%.0f USDT",
            )
            leverage = st.slider(
                "Max leverage",
                min_value=1,
                max_value=10,
                value=3,
            )

            col_buy, col_sell = st.columns(2)
            with col_buy:
                manual_buy = st.button(
                    "Buy",
                    width="stretch",
                    type="primary",
                )
            with col_sell:
                manual_sell = st.button(
                    "Sell",
                    width="stretch",
                )

            with st.expander("API credentials"):
                in_k = st.text_input(
                    "API key",
                    value=st.session_state["trader"].api_key,
                    type="password",
                )
                in_s = st.text_input(
                    "Secret key",
                    value=st.session_state["trader"].secret_key,
                    type="password",
                )
                in_p = st.text_input(
                    "Passphrase",
                    value=st.session_state["trader"].passphrase,
                    type="password",
                )
                st.session_state["trader"].update_credentials(in_k, in_s, in_p)
                if st.button("Test connection", width="stretch"):
                    res_bal = st.session_state["trader"].test_connection_and_balance()
                    if res_bal["status"] == "success":
                        st.success(f"Available: ${res_bal['avail_usdt']:,.2f}")
                    else:
                        st.error(res_bal["msg"])

            # 自动发单信号校验：唯一信号键防重发
            signal_key = f"{last_ts_val}:{pred_dir}"
            if (
                auto_trade_enabled
                and pred_dir in {"UP", "DOWN"}
                and st.session_state.get("last_auto_signal_key") != signal_key
            ):
                real_vol_now = float(df_live["realized_vol"].iloc[-1]) if "realized_vol" in df_live.columns else 0.002
                ord_res = st.session_state["trader"].execute_autonomous_step(
                    pred_dir=pred_dir,
                    last_close=last_price,
                    avail_usdt=float(risk_budget),
                    realized_vol=real_vol_now,
                )
                if ord_res["status"] == "success":
                    st.session_state["last_auto_signal_key"] = signal_key
                    st.toast(f"Paper order submitted: {ord_res['order_id']}")
                else:
                    st.warning(ord_res.get("msg", "Order submission failed."))

            if manual_buy or manual_sell:
                side = "buy" if manual_buy else "sell"
                limit_price = (
                    round(last_price * 0.9998, 1)
                    if side == "buy"
                    else round(last_price * 1.0002, 1)
                )
                take_profit = (
                    round(last_price * 1.006, 1)
                    if side == "buy"
                    else round(last_price * 0.994, 1)
                )
                stop_loss = (
                    round(last_price * 0.997, 1)
                    if side == "buy"
                    else round(last_price * 1.003, 1)
                )
                result = st.session_state["trader"].place_limit_order_with_tpsl(
                    side=side,
                    limit_price=limit_price,
                    size_contracts=1,
                    leverage=float(leverage),
                    take_profit_price=take_profit,
                    stop_loss_price=stop_loss,
                )
                if result["status"] == "success":
                    st.success(f"Order submitted: {result['order_id']}")
                else:
                    st.error(result["msg"])

        st.markdown(
            '<div class="section-label">Recent activity</div>',
            unsafe_allow_html=True,
        )

        activity_orders, activity_predictions = st.tabs([
            "Orders",
            "Predictions",
        ])

        with activity_orders:
            df_ord_logs = st.session_state["trader"].get_order_audit_logs(limit=10)
            if df_ord_logs.empty:
                st.caption("No paper orders yet.")
            else:
                display_columns = [
                    column
                    for column in [
                        "🕒 创建时戳",
                        "🎯 买卖方向",
                        "⚡ 自适应杠杆",
                        "🏷️ 开仓张数",
                        "💲 Maker 限单价",
                        "🏁 执行回禀",
                    ]
                    if column in df_ord_logs.columns
                ]
                render_dataframe(df_ord_logs[display_columns])

        with activity_predictions:
            df_comp = st.session_state["tuner"].get_recent_comparison_log(limit=10)
            if df_comp.empty:
                st.caption("No evaluated predictions yet.")
            else:
                render_dataframe(df_comp)

    # =============================================================
    # TAB 2: Automation (Sync cycle / History backfill / Model refresh)
    # =============================================================
    with tab_control:
        st.markdown("### Automation")
        st.caption("Data synchronization, history backfill and model refresh.")
        sync_col, history_col, model_col = st.columns(3, gap="large")

        with sync_col:
            render_section_title(
                "Sync cycle",
                "Fetch candles, oracle price and evaluate predictions.",
            )
            if st.button("Run sync", width="stretch", type="primary"):
                from src.pipeline.live_daemon import LiveDaemon
                with st.spinner("Running sync..."):
                    daemon = LiveDaemon(interval_seconds=360)
                    result = daemon.run_cycle_once()
                    st.session_state["last_daemon_res"] = result
                st.success("Sync completed")

        with history_col:
            render_section_title(
                "History backfill",
                "Load older OKX 5-minute candles.",
            )
            pages_to_fill = st.number_input(
                "Pages",
                min_value=1,
                max_value=100,
                value=5,
            )
            if st.button("Backfill", width="stretch"):
                with st.spinner("Loading history..."):
                    inserted = (
                        st.session_state["fetcher"]
                        .backfill_earlier_history_okx(
                            max_pages=int(pages_to_fill)
                        )
                    )
                st.success(f"{inserted:,} candles inserted")

        with model_col:
            render_section_title(
                "Model refresh",
                "Retrain and recalculate ensemble weights.",
            )
            if st.button("Retrain model", width="stretch"):
                with st.spinner("Training model..."):
                    config_mgr = get_config()
                    runner = PipelineRunner(config_mgr)
                    result = runner.run_all(
                        model_type="ensemble"
                    )
                    st.session_state["last_results"] = result
                st.success("Model updated")

    # =============================================================
    # TAB 3: Research (Database / Validation / Backtest)
    # =============================================================
    with tab_research:
        st.markdown("### Research")
        st.caption("Database inspection, validation and backtest results.")
        db_tab, validation_tab, backtest_tab = st.tabs([
            "Database",
            "Validation",
            "Backtest",
        ])

        with db_tab:
            table_map = {
                "Orders": "paper_trading_orders",
                "Candles": "ohlcv",
                "Predictions": "prediction_history",
                "Oracle": "chainlink_prices",
                "Funding": "funding",
                "Metadata": "meta",
            }
            selected_label = st.selectbox(
                "Dataset",
                list(table_map.keys()),
            )
            selected_table = table_map[selected_label]
            if not db_path.exists():
                st.warning("Database unavailable.")
            else:
                try:
                    with sqlite3.connect(db_path, timeout=10.0) as conn:
                        query = (
                            f'SELECT * FROM "{selected_table}" '
                            "ORDER BY rowid DESC LIMIT 50"
                        )
                        table_df = pd.read_sql_query(query, conn)
                    if table_df.empty:
                        st.caption("No records.")
                    else:
                        render_dataframe(table_df)
                except Exception as exc:
                    st.error(f"Query failed: {exc}")

        with validation_tab:
            validation_df = pd.DataFrame({
                "Control": [
                    "Oracle basis filter",
                    "CVD divergence filter",
                    "Purged time-series CV",
                    "Forecast amplitude cap",
                    "Neutral confidence gate",
                ],
                "Purpose": [
                    "Reject abnormal futures premium",
                    "Detect weakening buyer flow",

                    "Reduce temporal leakage",
                    "Avoid unrealistic future candles",
                    "Avoid low-conviction trades",
                ],
            })
            render_dataframe(validation_df)

        with backtest_tab:
            result = st.session_state.get("last_results")
            if not result or "backtest" not in result:
                st.info("Run model refresh to generate a backtest.")
            else:
                bt = result["backtest"]
                metrics = bt["metrics"]
                metric_cols = st.columns(4)
                metric_cols[0].metric(
                    "Return",
                    f"{metrics.get('total_return_pct', 0):.2f}%",
                )
                metric_cols[1].metric(
                    "Sharpe",
                    f"{metrics.get('sharpe_ratio', 0):.2f}",
                )
                metric_cols[2].metric(
                    "Max drawdown",
                    f"{metrics.get('max_drawdown_pct', 0):.2f}%",

                )
                metric_cols[3].metric(
                    "Win rate",

                    f"{metrics.get('win_rate_pct', 0):.2f}%",
                )

                fig_eq = plot_equity_curve(
                    bt["equity_df"],

                    bt["trades_df"],
                    title="Strategy equity",

                )
                render_plotly(fig_eq)


if __name__ == "__main__":
    render_dashboard()
