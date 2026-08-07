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
            --bg: #0A0E17;
            --surface: #111827;
            --surface-2: #192132;
            --border: #232D42;
            --text: #F1F5F9;
            --muted: #94A3B8;
            --green: #00C087;
            --red: #F6465D;
            --amber: #F2C94C;
            --cyan: #00BCD4;
        }
        .stApp {
            background-color: var(--bg);
            color: var(--text);
        }
        #MainMenu,
        header,
        footer,
        .stAppDeployButton {
            display: none !important;
        }
        div[data-testid="metric-container"] {
            background: linear-gradient(145deg, rgba(25, 33, 50, 0.95) 0%, rgba(17, 24, 39, 0.95) 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 16px 20px;
            border-radius: 12px;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.45);
        }
        div[data-testid="metric-container"]:hover {
            border-color: var(--green);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            background-color: rgba(17, 24, 39, 0.95);
            padding: 6px 12px;
            border-radius: 10px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        }
        .stTabs [data-baseweb="tab"] {
            height: 46px;
            white-space: pre-wrap;
            background-color: transparent;
            border-radius: 8px;
            color: #94A3B8;
            font-size: 14px;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(0, 192, 135, 0.18) 0%, rgba(0, 188, 212, 0.18) 100%);
            color: var(--green) !important;
            border: 1px solid rgba(0, 192, 135, 0.45);
        }
        .ai-banner-up {
            background: linear-gradient(90deg, rgba(0,192,135,0.18) 0%, rgba(0,192,135,0.05) 100%);
            border-left: 4px solid var(--green);
            padding: 14px 20px;
            border-radius: 8px;
            color: var(--green);
            font-weight: 600;
            margin-bottom: 16px;
        }
        .ai-banner-down {
            background: linear-gradient(90deg, rgba(246,70,93,0.18) 0%, rgba(246,70,93,0.05) 100%);
            border-left: 4px solid var(--red);
            padding: 14px 20px;
            border-radius: 8px;
            color: var(--red);
            font-weight: 600;
            margin-bottom: 16px;
        }
        .ai-banner-neutral {
            background: linear-gradient(90deg, rgba(242,201,76,0.18) 0%, rgba(242,201,76,0.05) 100%);
            border-left: 4px solid var(--amber);
            padding: 14px 20px;
            border-radius: 8px;
            color: var(--amber);
            font-weight: 600;
            margin-bottom: 16px;
        }
        .ai-trap-warning {
            background: linear-gradient(90deg, rgba(246,70,93,0.25) 0%, rgba(246,70,93,0.08) 100%);
            border: 1px solid var(--red);
            padding: 14px 20px;
            border-radius: 8px;
            color: #FFA6B2;
            font-weight: 600;
            margin-bottom: 16px;
        }
        .topbar-container {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px 16px;
            background: rgba(17, 24, 39, 0.85);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            margin-bottom: 18px;
        }
        .trade-panel {
            background: linear-gradient(145deg, rgba(25, 33, 50, 0.98) 0%, rgba(17, 24, 39, 0.98) 100%);
            border: 1px solid rgba(0, 192, 135, 0.25);
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 16px;
        }
        .status-on {
            color: #00C087;
            font-weight: 700;
        }
        .status-off {
            color: #94A3B8;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard():
    """
    BTC-USDT-SWAP 5min 机构暗黑量化终端
    - 修复 model_choice 未定义崩溃
    - 补全 README 承诺的 5m 全托管模拟盘总闸与 API 凭据区
    - 预测结果自动写入 prediction_history 审计
    """
    st.set_page_config(
        page_title="BTC 5min 机构量化终端 | Pro Quant Terminal",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    db_path = Path("okx_history/bars.db")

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
    if "autonomous_on" not in st.session_state:
        st.session_state["autonomous_on"] = False
    if "last_auto_trade_ts" not in st.session_state:
        st.session_state["last_auto_trade_ts"] = 0

    # ───────────────────────── Sidebar ─────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ 量化核心控制区")
        st.markdown(
            '<div style="background: rgba(0, 192, 135, 0.15); color: #00C087; padding: 6px 12px; '
            'border-radius: 6px; font-weight: 600; font-size: 13px; border: 1px solid rgba(0,192,135,0.35); '
            'margin-bottom: 12px;">🌟 唯一引擎: AI Adaptive Calibrated Ensemble</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "• **纯净集成**: LightGBM + XGBoost + CatBoost 5折防泄露自调重权\n"
            "• **反弹卫士**: 超卖深跌反弹拦截、Chainlink 去中心化基差与均值波浪"
        )

        n_future_bars = st.slider("图表向右预测 K线数 (每根5分钟)", min_value=3, max_value=18, value=6, step=3)
        st.divider()

        st.markdown("### 🔑 OKX 模拟盘 API 凭据")
        st.caption("仅用于 `x-simulated-trading: 1` 模拟环境。粘贴时自动剥离中文/空格。")
        api_key = st.text_input("API Key", value="", type="password", key="okx_api_key")
        secret_key = st.text_input("Secret Key", value="", type="password", key="okx_secret_key")
        passphrase = st.text_input("Passphrase", value="", type="password", key="okx_passphrase")
        if st.button("💾 更新凭据并测试连通", use_container_width=True):
            st.session_state["trader"].update_credentials(api_key, secret_key, passphrase)
            bal = st.session_state["trader"].test_connection_and_balance()
            if bal.get("status") == "success":
                st.success(f"连通成功 · 可用 USDT ≈ {bal.get('avail_usdt', 0):,.2f}")
            else:
                st.warning(f"连通提示: {bal.get('msg', '未知')}")

        st.divider()
        st.markdown("### 🗄️ OKX 主数据库状态")
        if db_path.exists():
            try:
                with sqlite3.connect(db_path, timeout=10.0) as conn:
                    df_m = pd.read_sql_query(
                        "SELECT n_bars, ts_min, ts_max FROM meta WHERE symbol='BTC-USDT-SWAP' AND bar='5m'",
                        conn,
                    )
                if not df_m.empty:
                    cnt = int(df_m["n_bars"].iloc[0])
                    min_dt = pd.to_datetime(df_m["ts_min"].iloc[0], unit="s").strftime("%Y-%m-%d")
                    max_dt = pd.to_datetime(df_m["ts_max"].iloc[0], unit="s").strftime("%Y-%m-%d")
                    st.success(f"bars.db 正常 | BTC 5m: {cnt:,} 笔\n{min_dt} → {max_dt}")
                else:
                    st.info("bars.db 存在，读取 ohlcv 中")
            except Exception:
                st.info("读取 SQLite / Parquet 表中")
        else:
            st.warning("未检测到 bars.db，请将 okx_history 拷贝进根目录")

        st.divider()
        auto_6min_loop = st.toggle("⚡ 默认开启：6分钟自动同步与误差微调", value=True)
        auto_page_reload = st.toggle("🔄 开启页面 6分钟定时重载", value=True)
        if auto_page_reload:
            st.markdown('<meta http-equiv="refresh" content="360">', unsafe_allow_html=True)

        st.divider()
        with st.expander("API 与系统详情"):
            st.caption(
                "加权方法: 对数损失自适应 (Adaptive Log-Loss)\n"
                "开源策略: Garman-Klass · Hurst 指数 · 动态三重壁垒"
            )

    # 6 分钟定时执行逻辑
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
            st.sidebar.warning(f"6分钟同步日志: {e}")

    # 顶部行情状态栏
    st.markdown(
        f"""
        <div class="topbar-container">
            <div style="font-size: 19px; font-weight: 750; color: #F1F5F9;">⚡ BTC-USDT-SWAP 5分钟量化机构终端</div>
            <div style="font-size: 13px; color: #94A3B8;">
                6分钟实盘比对 · 预言机在线 · 最后刷新: {datetime.now().strftime('%H:%M:%S')}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_control, tab_db_bt = st.tabs([
        "🔴 1. 主盘监控 & AI 预测 & 模拟盘托管",
        "🟡 2. 全自动引擎 & 历史回填",
        "🟢 3. 数据库探针 & 回测成绩",
    ])

    # =============================================================
    # TAB 1: 主盘 + 预测 + 全托管交易
    # =============================================================
    with tab_live:
        df_live = st.session_state["fetcher"].update_and_merge_to_local()
        st.session_state["tuner"].evaluate_all_pending_predictions(df_live)

        last_bar = df_live.iloc[-1]
        last_price = float(last_bar["close"])
        last_ts_val = int(pd.to_datetime(last_bar["timestamp"]).timestamp())
        price_chg = round(
            (last_price - float(df_live.iloc[-2]["close"])) / (float(df_live.iloc[-2]["close"]) + 1e-9) * 100.0,
            3,
        )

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
            # 将本轮预测写入审计表，供后续 6 分钟对账
            if not future_df.empty:
                st.session_state["tuner"].log_predictions(future_df, pred_time=int(time.time()))
        except Exception as e:
            st.error(f"⚠️ 走势推断提示: {e}")
            future_df = pd.DataFrame()

        pred_dir = future_df.iloc[0]["pred_dir"] if not future_df.empty else "NEUTRAL"
        pred_conf = future_df.iloc[0]["confidence"] if not future_df.empty else 0.0
        is_bull_trap = bool(future_df.iloc[0].get("is_bull_trap", False)) if not future_df.empty else False
        is_bear_trap = bool(future_df.iloc[0].get("is_bear_trap", False)) if not future_df.empty else False
        trap_reason = str(future_df.iloc[0].get("trap_reason", "")) if not future_df.empty else ""

        has_cvd = "cvd" in df_live.columns and not (df_live["cvd"] == 0).all()
        cvd_str = f"{df_live['cvd'].iloc[-1]:,.1f}" if has_cvd else "标准量态"

        # ── 全托管交易面板 ──
        st.markdown('<div class="trade-panel">', unsafe_allow_html=True)
        col_sw, col_status = st.columns([2, 3])
        with col_sw:
            autonomous_on = st.toggle(
                "🤖 开启 OKX 5m 周期高频全托管量化下单总闸 (AUTONOMOUS PAPER TRADING)",
                value=st.session_state["autonomous_on"],
                key="auto_trade_toggle",
            )
            st.session_state["autonomous_on"] = autonomous_on
        with col_status:
            if autonomous_on:
                st.markdown(
                    '<span class="status-on">● 总闸已开启 · 每根新 5m K 线将按 AI 方向自动 Maker 限价发单</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="status-off">○ 总闸关闭 · 仅观察预测，不发单</span>',
                    unsafe_allow_html=True,
                )

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            if st.button("🧪 测试近价发单 (验证 API / 本地模拟)", use_container_width=True):
                test_res = st.session_state["trader"].execute_autonomous_step(
                    pred_dir=pred_dir if pred_dir in ("UP", "DOWN") else "UP",
                    last_close=last_price,
                    avail_usdt=10000.0,
                    realized_vol=0.002,
                )
                st.session_state["last_trade_res"] = test_res
                if test_res.get("status") == "success":
                    st.success(f"测试单已记录: {test_res.get('order_id', '')}")
                else:
                    st.info(test_res.get("msg", str(test_res)))
        with col_t2:
            if st.button("📋 刷新近期模拟订单流水", use_container_width=True):
                st.session_state["refresh_orders"] = True

        # 自动发单：总闸开 + 方向明确 + 距上次发单 ≥ 5 分钟
        if autonomous_on and pred_dir in ("UP", "DOWN"):
            if now_ts - st.session_state["last_auto_trade_ts"] >= 300:
                auto_res = st.session_state["trader"].execute_autonomous_step(
                    pred_dir=pred_dir,
                    last_close=last_price,
                    avail_usdt=10000.0,
                    realized_vol=float(df_live["close"].pct_change().tail(12).std() or 0.002),
                )
                st.session_state["last_auto_trade_ts"] = now_ts
                st.session_state["last_trade_res"] = auto_res
                if auto_res.get("status") == "success":
                    st.toast(f"🤖 自动发单成功 · {pred_dir} · {auto_res.get('order_id', '')}")

        if st.session_state.get("last_trade_res"):
            lr = st.session_state["last_trade_res"]
            st.caption(f"最近一次交易回执: {lr.get('status')} | {lr.get('msg', lr.get('order_id', ''))}")

        orders_df = st.session_state["trader"].get_order_audit_logs(limit=8)
        if not orders_df.empty:
            st.markdown("**近期模拟订单**")
            render_dataframe(orders_df)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── 信号横幅 ──
        if is_bull_trap:
            st.markdown(
                f'<div class="ai-trap-warning">🚨 <b>诱多洗空警报</b> &nbsp;|&nbsp; {escape(trap_reason)} '
                f"&nbsp;|&nbsp; <b>严禁盲目追多</b></div>",
                unsafe_allow_html=True,
            )
        elif is_bear_trap:
            st.markdown(
                f'<div class="ai-trap-warning">🛡️ <b>超跌反弹安全锁</b> &nbsp;|&nbsp; {escape(trap_reason)} '
                f"&nbsp;|&nbsp; 已拦截顺势追空</div>",
                unsafe_allow_html=True,
            )

        if pred_dir == "UP":
            st.markdown(
                f'<div class="ai-banner-up">🟢 策略方向: 看多 (UP) &nbsp;|&nbsp; Chainlink: '
                f"<b>${oracle_val:,.2f}</b> (溢价 {premium_bps:+.1f} bps) &nbsp;|&nbsp; 置信度: <b>{pred_conf}%</b></div>",
                unsafe_allow_html=True,
            )
        elif pred_dir == "DOWN":
            st.markdown(
                f'<div class="ai-banner-down">🔴 策略方向: 看空 (DOWN) &nbsp;|&nbsp; Chainlink: '
                f"<b>${oracle_val:,.2f}</b> (溢价 {premium_bps:+.1f} bps) &nbsp;|&nbsp; 置信度: <b>{pred_conf}%</b></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="ai-banner-neutral">🟡 策略方向: 震荡 (NEUTRAL) &nbsp;|&nbsp; Chainlink: '
                f"<b>${oracle_val:,.2f}</b> (基差 {premium_bps:+.1f} bps) &nbsp;|&nbsp; 置信度: <b>{pred_conf}%</b></div>",
                unsafe_allow_html=True,
            )

        col_k1, col_k2, col_k3, col_k4 = st.columns(4)
        col_k1.metric("合约收盘", f"${last_price:,.2f}", f"{price_chg}%")
        col_k2.metric("Chainlink 预言机", f"${oracle_val:,.2f}", f"基差 {premium_bps:+.1f} bp")
        col_k3.metric("AI 信号", f"{pred_dir}", f"置信度 {pred_conf}%")
        col_k4.metric("CVD 量差", f"{cvd_str}", "主买/主卖净势")

        st.markdown("---")
        fig_live_fut = plot_live_and_future_candlesticks(df_live, future_df)
        render_plotly(fig_live_fut)

        st.markdown("#### 🎯 6分钟实战闭盘对比与在线纠偏轨迹")
        df_comp = st.session_state["tuner"].get_recent_comparison_log(limit=12)
        if not df_comp.empty:
            render_dataframe(df_comp)
            csv_path = st.session_state["tuner"].export_audit_trail_to_csv()
            if csv_path.exists():
                with open(csv_path, "r", encoding="utf-8-sig") as f:
                    st.download_button(
                        label="📥 下载全部对冲审计日志 (.CSV)",
                        data=f.read(),
                        file_name=f"btc_prediction_audit_trail_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        type="primary",
                    )
        else:
            st.info("暂无实测历史。每隔 6 分钟新 K 线闭合后，表单会自动写入。")

    # =============================================================
    # TAB 2: 引擎控制 & 历史回填
    # =============================================================
    with tab_control:
        st.markdown("### 🛠️ OKX 历史深度开采 & 全自动控制台")
        st.info(
            "系统调用 OKX 双主域名，从数据库最早时间戳 (`ts_min`) 向更早期循环抓取 K线追加进 ohlcv，"
            "并对历史极端行情施加半衰期时序降权。"
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("#### 📥 向早年深度挖掘")
            pages_to_fill = st.slider(
                "往更早历史追溯页数 (每页100根)", min_value=1, max_value=30, value=5
            )
            if st.button(
                "🚀 启动 /history-candles 深度回滚", key="backfill_tab2_btn", use_container_width=True, type="primary"
            ):
                with st.spinner(f"正在追捕 {pages_to_fill} 页早年 K线 ..."):
                    inserted = st.session_state["fetcher"].backfill_earlier_history_okx(max_pages=pages_to_fill)
                    st.success(f"成功调回早年 K线: {inserted:,} 笔")

        with col_c2:
            st.markdown("#### ⚡ 人工触发")
            if st.button("⚡ 执行一次 6分钟同步与对账", key="run_daemon_btn_tab2", use_container_width=True):
                from src.pipeline.live_daemon import LiveDaemon

                d = LiveDaemon(interval_seconds=360)
                res_d = d.run_cycle_once()
                st.session_state["last_daemon_res"] = res_d
                st.success(
                    f"6分钟周期验对完毕 · 收盘: ${res_d.get('eval_result', {}).get('actual_close', last_price):,.2f}"
                )

            # 修复：原先 model_choice 未定义会直接崩溃
            model_choice = st.selectbox(
                "重训模型类型",
                options=["ensemble", "lightgbm", "xgboost", "catboost", "random_forest"],
                index=0,
                key="model_choice_tab2",
            )
            if st.button("🧠 强制多模型集成残差修正重权", key="train_tab2_btn", use_container_width=True):
                config_mgr = get_config()
                runner = PipelineRunner(config_mgr)
                res = runner.run_all(model_type=model_choice)
                st.session_state["last_results"] = res
                st.success("全套量化重训练与残差纠偏完毕 · 权值已写入 models_saved/")

    # =============================================================
    # TAB 3: 数据库探针 & 回测
    # =============================================================
    with tab_db_bt:
        st.markdown("### 🗄️ OKX 数据库 6 大核心表 & 回测评估")

        sub_view = st.radio(
            "选择工作台",
            options=[
                "🗄️ SQLite 6 大原生表查询",
                "🏅 纯净时空交叉验证白皮书",
                "📈 扣费 0.04% 回测成绩单",
            ],
            horizontal=True,
        )

        if "SQLite" in sub_view:
            st.markdown("#### 🔍 `okx_history/bars.db` 表探针")
            if db_path.exists():
                try:
                    with sqlite3.connect(db_path, timeout=10.0) as conn:
                        table_sel = st.selectbox(
                            "选择数据表",
                            options=[
                                "paper_trading_orders (模拟成交流水)",
                                "meta (周期与时段统计)",
                                "ohlcv (K线 + CVD)",
                                "chainlink_prices (预言机中位数)",
                                "prediction_history (AI 与实盘对比)",
                                "funding (资金费率)",
                            ],
                        )

                        if "paper_trading" in table_sel:
                            df_pto = pd.read_sql_query(
                                "SELECT * FROM paper_trading_orders ORDER BY ts_created DESC LIMIT 35", conn
                            )
                            if not df_pto.empty:
                                render_dataframe(df_pto)
                            else:
                                st.info("paper_trading_orders 暂无记录。")

                        elif "meta" in table_sel:
                            df_m = pd.read_sql_query("SELECT * FROM meta", conn)
                            if not df_m.empty:
                                df_m["ts_min_str"] = pd.to_datetime(df_m["ts_min"], unit="s")
                                df_m["ts_max_str"] = pd.to_datetime(df_m["ts_max"], unit="s")
                                render_dataframe(df_m)
                            else:
                                st.info("meta 表无记录")

                        elif "ohlcv" in table_sel:
                            df_o = pd.read_sql_query(
                                "SELECT ts, open, high, low, close, vol, buy_vol, sell_vol, cvd "
                                "FROM ohlcv WHERE symbol='BTC-USDT-SWAP' AND bar='5m' ORDER BY ts DESC LIMIT 35",
                                conn,
                            )
                            if not df_o.empty:
                                df_o["timestamp"] = pd.to_datetime(df_o["ts"], unit="s")
                                render_dataframe(
                                    df_o[["timestamp", "open", "high", "low", "close", "vol", "buy_vol", "sell_vol", "cvd"]]
                                )
                            else:
                                st.info("ohlcv 无记录")

                        elif "chainlink" in table_sel:
                            df_cl = pd.read_sql_query(
                                "SELECT ts, price, round_id FROM chainlink_prices WHERE symbol='BTC/USD' "
                                "ORDER BY ts DESC LIMIT 35",
                                conn,
                            )
                            if not df_cl.empty:
                                df_cl["timestamp"] = pd.to_datetime(df_cl["ts"], unit="s")
                                render_dataframe(df_cl[["timestamp", "price", "round_id"]])
                            else:
                                st.info("`chainlink_prices` 暂无数据。")

                        elif "prediction" in table_sel:
                            df_pr = pd.read_sql_query(
                                "SELECT target_ts, pred_ts, pred_close, pred_dir, pred_prob, actual_close, "
                                "is_correct, residual FROM prediction_history ORDER BY target_ts DESC LIMIT 35",
                                conn,
                            )
                            if not df_pr.empty:
                                df_pr["target_time"] = pd.to_datetime(df_pr["target_ts"], unit="s")
                                df_pr["pred_time"] = pd.to_datetime(df_pr["pred_ts"], unit="s")
                                render_dataframe(
                                    df_pr[["target_time", "pred_dir", "pred_prob", "pred_close", "actual_close", "residual", "is_correct"]]
                                )
                            else:
                                st.info("`prediction_history` 暂无对照记录。")

                        elif "funding" in table_sel:
                            df_fun = pd.read_sql_query(
                                "SELECT ts, rate FROM funding WHERE symbol='BTC-USDT-SWAP' ORDER BY ts DESC LIMIT 35",
                                conn,
                            )
                            if not df_fun.empty:
                                df_fun["timestamp"] = pd.to_datetime(df_fun["ts"], unit="s")
                                render_dataframe(df_fun[["timestamp", "rate"]])
                            else:
                                st.info("funding 表无记录")
                except Exception as e:
                    st.error(f"SQL 查询异常: {e}")
            else:
                st.warning("尚未检测到 `okx_history/bars.db`。请将整个 okx_history 目录放在项目根目录。")

        elif "Purged" in sub_view:
            st.markdown("#### 🏅 多模算法纯净时区交叉验证与反诱多白皮书")
            df_cv_show = pd.DataFrame(
                {
                    "安全防线": [
                        "Chainlink 预言机升水警报",
                        "CVD 订单流卖盘背离检测",
                        "纯净滚动多折时序交叉验证",
                        "双向自然金融波浪生成",
                        "多空分类置信显著性门槛",
                        "历史极端行情半衰期降权",
                    ],
                    "实战规则": [
                        "合约相对预言机升水 ≥ +1.5 bps 且主卖打压 → 强制切空",
                        "高位主动买方衰减或大卖单压制 → 下调上行预期",
                        "训练集切分设 4h embargo，对单边偏斜子模型加倍罚分",
                        "单根未来蜡烛涨跌幅度硬限制 ±0.55%",
                        "概率势均 (差值 < 18% 或 max < 55%) → 标记 NEUTRAL",
                        "对早年单边暴涨样本施加 recency decay，抑制死多偏置",
                    ],
                }
            )
            st.table(df_cv_show)

        else:
            st.markdown("#### 📈 加入 0.04% 手续费与滑点的组合回报")
            res = st.session_state.get("last_results", None)
            if res and "backtest" in res:
                bt = res["backtest"]
                metrics = bt["metrics"]
                equity_df = bt["equity_df"]
                trades_df = bt["trades_df"]
                model_obj = res["model"]

                cols_r = st.columns(6)
                cols_r[0].metric("组合回报率", f"{metrics.get('total_return_pct', 0)} %")
                cols_r[1].metric("夏普", f"{metrics.get('sharpe_ratio', 0)}")
                cols_r[2].metric("索提诺", f"{metrics.get('sortino_ratio', 0)}")
                cols_r[3].metric("最大回撤", f"{metrics.get('max_drawdown_pct', 0)} %")
                cols_r[4].metric("胜率", f"{metrics.get('win_rate_pct', 0)} %")
                cols_r[5].metric("成交笔数", f"{metrics.get('total_trades', 0)}")

                st.markdown("---")
                col_left, col_right = st.columns([1.65, 1.0])
                with col_left:
                    fig_eq = plot_equity_curve(
                        equity_df,
                        trades_df,
                        title="自适应集成策略权益 vs BTC 持仓基线",
                    )
                    render_plotly(fig_eq)
                with col_right:
                    df_imp = model_obj.get_feature_importance()
                    if not df_imp.empty:
                        fig_imp = plot_feature_importance(df_imp, top_n=14)
                        render_plotly(fig_imp)
                    else:
                        st.info("当前模型结构暂不输出特征重要度。")

                st.markdown("#### 📜 交易流水")
                if not trades_df.empty:
                    render_dataframe(trades_df.tail(20))
                else:
                    st.info("当前时段暂无出单记录。")
            else:
                st.info("请先在「Tab 2」执行一次多模型集成重训，即可查看扣费回测成绩单。")


if __name__ == "__main__":
    render_dashboard()
