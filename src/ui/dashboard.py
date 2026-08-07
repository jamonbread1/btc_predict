import os
import time
import sqlite3
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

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
    """
    高端对冲机构冷枪黑专业终端 CSS 样式 (Minimalist Institutional Dark Theme)
    - 绝无花哨无用多余卡片，高精数字对比度，强制去除右上角点点点与 Deploy 云键
    """
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0A0D14;
            color: #E2E8F0;
        }
        #MainMenu {
            visibility: hidden !important;
            display: none !important;
        }
        header {
            visibility: hidden !important;
            display: none !important;
        }
        .stAppDeployButton {
            visibility: hidden !important;
            display: none !important;
        }
        footer {
            visibility: hidden !important;
            display: none !important;
        }
        div[data-testid="metric-container"] {
            background: linear-gradient(145deg, rgba(18, 23, 33, 0.95) 0%, rgba(13, 17, 26, 0.95) 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 14px 18px;
            border-radius: 10px;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.45);
            transition: all 0.25s ease-in-out;
        }
        div[data-testid="metric-container"]:hover {
            border-color: #00C087;
            transform: translateY(-2px);
            box-shadow: 0 6px 22px rgba(0, 192, 135, 0.15);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 14px;
            background-color: rgba(14, 18, 26, 0.95);
            padding: 8px 14px;
            border-radius: 10px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        }
        .stTabs [data-baseweb="tab"] {
            height: 48px;
            white-space: pre-wrap;
            background-color: transparent;
            border-radius: 8px;
            color: #94A3B8;
            font-size: 15px;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(0, 192, 135, 0.15) 0%, rgba(0, 188, 212, 0.15) 100%);
            color: #00C087 !important;
            border: 1px solid rgba(0, 192, 135, 0.4);
        }
        .badge-green {
            background: rgba(0, 192, 135, 0.15);
            color: #00C087;
            padding: 5px 12px;
            border-radius: 6px;
            font-size: 13px;
            font-weight: 600;
            border: 1px solid rgba(0, 192, 135, 0.35);
        }
        .badge-blue {
            background: rgba(0, 188, 212, 0.15);
            color: #00E5FF;
            padding: 5px 12px;
            border-radius: 6px;
            font-size: 13px;
            font-weight: 600;
            border: 1px solid rgba(0, 188, 212, 0.35);
        }
        .ai-banner-up {
            background: linear-gradient(90deg, rgba(0,192,135,0.18) 0%, rgba(0,192,135,0.05) 100%);
            border-left: 4px solid #00C087;
            padding: 14px 20px;
            border-radius: 6px;
            color: #00C087;
            font-weight: 600;
            margin-bottom: 16px;
        }
        .ai-banner-down {
            background: linear-gradient(90deg, rgba(246,70,93,0.18) 0%, rgba(246,70,93,0.05) 100%);
            border-left: 4px solid #F6465D;
            padding: 14px 20px;
            border-radius: 6px;
            color: #F6465D;
            font-weight: 600;
            margin-bottom: 16px;
        }
        .ai-banner-neutral {
            background: linear-gradient(90deg, rgba(242,201,76,0.18) 0%, rgba(242,201,76,0.05) 100%);
            border-left: 4px solid #F2C94C;
            padding: 14px 20px;
            border-radius: 6px;
            color: #F2C94C;
            font-weight: 600;
            margin-bottom: 16px;
        }
        .ai-trap-warning {
            background: linear-gradient(90deg, rgba(255,82,82,0.22) 0%, rgba(255,82,82,0.08) 100%);
            border: 1px solid #FF5252;
            padding: 14px 20px;
            border-radius: 8px;
            color: #FF8A80;
            font-weight: 600;
            margin-bottom: 16px;
            box-shadow: 0 4px 15px rgba(255,82,82,0.15);
        }
        .bot-active-card {
            background: linear-gradient(135deg, rgba(0,192,135,0.20) 0%, rgba(0,140,100,0.35) 100%);
            border: 1px solid #00C087;
            border-radius: 12px;
            padding: 16px;
            color: #00C087;
            font-weight: 600;
            text-align: center;
            margin-bottom: 16px;
            box-shadow: 0 4px 20px rgba(0, 192, 135, 0.2);
        }
        </style>
        """,
        unsafe_allow_html=True
    )


def render_dashboard():
    """
    渲染 BTC-USDT-SWAP 5min 极简深冷版专业量化终极终端 Dashboard
    - 绝无挤在单页，全屏 K线巨幕与 OKX 全托管发单指挥舱双开！
    """
    st.set_page_config(
        page_title="BTC 5min 机构深色量化终端 | Quant Prediction Pro",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    inject_custom_css()

    st.markdown("### ⚡ BTC-USDT-SWAP 5m 机构深度预测与全托管高频限价量化舱 | Institutional Quant Pro")
    
    st.sidebar.markdown("### ⚙️ 策略智能驱动内核")
    st.sidebar.markdown(f'<div class="badge-green">🌟 唯一核心: AI Adaptive Calibrated Ensemble</div>', unsafe_allow_html=True)
    st.sidebar.caption("• **纯净集成**: LightGBM + XGBoost + CatBoost 5折时钟断层自调重权\n• **反洗机制**: 内置预言机升贴水溢价、主卖打压拦截与自然交错波浪\n• **托管下发**: OKX v5 模拟盘 5m 定长开平，全自算合单张数与 Maker 限价")
    model_choice = "ensemble"

    n_future_bars = st.sidebar.slider("图表向右延伸预测 K线数", min_value=3, max_value=18, value=6, step=3, help="每根5分钟，6根对应未来30分钟预测")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🗄️ OKX 数据库主库联机 (okx_history/bars.db)")
    db_path = Path("okx_history/bars.db")
    if db_path.exists():
        try:
            with sqlite3.connect(db_path, timeout=10.0) as conn:
                df_meta = pd.read_sql_query("SELECT n_bars, ts_min, ts_max FROM meta WHERE symbol='BTC-USDT-SWAP' AND bar='5m'", conn)
            if not df_meta.empty:
                cnt = int(df_meta['n_bars'].iloc[0])
                ts_min = pd.to_datetime(df_meta['ts_min'].iloc[0], unit='s').strftime('%Y-%m-%d')
                ts_max = pd.to_datetime(df_meta['ts_max'].iloc[0], unit='s').strftime('%Y-%m-%d')
                st.sidebar.markdown(f'<div class="badge-green">✅ bars.db 主库连接就绪</div>', unsafe_allow_html=True)
                st.sidebar.caption(f"**BTC-USDT-SWAP (5m)**: {cnt:,} 笔记录\n**区间**: {ts_min} 至 {ts_max}")
            else:
                st.sidebar.markdown(f'<div class="badge-blue">⚡ bars.db 在列，实时读取 ohlcv 中</div>', unsafe_allow_html=True)
        except Exception:
            st.sidebar.info("📂 正在适配读取 okx_history Parquet / 默认备用")
    else:
        st.sidebar.markdown(f'<div style="background: rgba(242,201,76,0.12); color: #F2C94C; padding: 10px; border-radius: 8px; font-size: 13px; border: 1px solid rgba(242,201,76,0.3);">📌 <b>路径提示</b>: 尚未在根目录找到 <code>okx_history/bars.db</code>。将文件夹放至根目录即可开启原生 SQLite 解析。</div>', unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🌐 6分钟自动拉取与对准自检")
    auto_6min_loop = st.sidebar.checkbox(
        "⚡ 默认开启：6分钟拉取 + 预言机基差 + 实收对付微调",
        value=True,
        help="开启后每6分钟自动连接 SQLite、更新预言机现货并结案所有实战对冲验对！"
    )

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

    now_ts = int(time.time())
    last_run_ts = st.session_state.get("last_6min_run_ts", 0)
    if auto_6min_loop and (now_ts - last_run_ts >= 360 or last_run_ts == 0):
        try:
            with st.spinner("🌐 正在执行 6分钟K线同步、预言机报价对齐并结平所有历史待查验收单..."):
                from src.pipeline.live_daemon import LiveDaemon
                daemon = LiveDaemon(interval_seconds=360)
                res_daemon = daemon.run_cycle_once()
                st.session_state["last_6min_run_ts"] = now_ts
                st.session_state["last_daemon_res"] = res_daemon
                st.sidebar.caption(f"⚡ 已于 {datetime.now().strftime('%H:%M:%S')} 完成 6分钟自整验收")
        except Exception as e:
            st.sidebar.warning(f"6分钟同步循环建议: {e}")

    # 3 大业务工作中心分页 (纯净、宽阔、不再有左右狭挤的烦躁)
    tab_live, tab_trade, tab_db_bt = st.tabs([
        "🔴 📊 实时行情 K线巨幕 & AI 未来走势推算核心 (Quant Chart Engine)",
        "🎮 ⚡ OKX 5m 模拟盘全托管自动化交易指挥舱 (Paper Trading Bot)",
        "🟢 🗄️ OKX 库 6大主表探针、深向早追溯与回测专场"
    ])

    # =============================================================
    # TAB 1: 🔴 📊 实时行情 K线巨幕 & AI 未来走势推算核心
    # =============================================================
    with tab_live:
        df_live = st.session_state["fetcher"].update_and_merge_to_local()
        st.session_state["tuner"].evaluate_all_pending_predictions(df_live)

        last_bar = df_live.iloc[-1]
        last_price = float(last_bar["close"])
        last_ts_val = int(pd.to_datetime(last_bar["timestamp"]).timestamp())
        price_chg = round((last_price - float(df_live.iloc[-2]["close"])) / (float(df_live.iloc[-2]["close"]) + 1e-9) * 100.0, 3)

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
            st.error(f"⚠️ 生成预测未来线提示: {e}")
            future_df = pd.DataFrame()

        pred_dir = future_df.iloc[0]["pred_dir"] if not future_df.empty else "NEUTRAL"
        pred_conf = future_df.iloc[0]["confidence"] if not future_df.empty else 0.0
        is_bull_trap = bool(future_df.iloc[0].get("is_bull_trap", False)) if not future_df.empty else False
        is_bear_trap = bool(future_df.iloc[0].get("is_bear_trap", False)) if not future_df.empty else False
        trap_reason = str(future_df.iloc[0].get("trap_reason", "")) if not future_df.empty else ""

        has_cvd = "cvd" in df_live.columns and not (df_live["cvd"] == 0).all()
        cvd_str = f"{df_live['cvd'].iloc[-1]:,.1f}" if has_cvd else "标准交易态"

        if is_bull_trap:
            st.markdown(f'<div class="ai-trap-warning">🚨 <b>做多陷阱警报 (BULL TRAP ALERT)</b> &nbsp;|&nbsp; {trap_reason} &nbsp;|&nbsp; <b>严禁盲目追多！</b> AI反诱多防线已拦截连涨假象，转为下跌回调预测！</div>', unsafe_allow_html=True)
        elif is_bear_trap:
            st.markdown(f'<div class="ai-trap-warning">🛡️ <b>多头超跌拐点 (BEAR TRAP ALERT)</b> &nbsp;|&nbsp; {trap_reason} &nbsp;|&nbsp; 出现短时深跌背离支撑，防范空头诱空洗盘！</div>', unsafe_allow_html=True)

        if pred_dir == "UP":
            st.markdown(f'<div class="ai-banner-up">🟢 AI 多周期集成策略研判: 看多 (BULLISH UP) &nbsp;|&nbsp; Chainlink 现价: <b>${oracle_val:,.2f}</b> (溢价 {premium_bps:+.1f} bps) &nbsp;|&nbsp; 动态置信度: <b>{pred_conf}%</b> &nbsp;|&nbsp; 订单买量正向发散</div>', unsafe_allow_html=True)
        elif pred_dir == "DOWN":
            st.markdown(f'<div class="ai-banner-down">🔴 AI 多周期集成策略研判: 看空调偏 (BEARISH DOWN) &nbsp;|&nbsp; Chainlink 现价: <b>${oracle_val:,.2f}</b> (溢价 {premium_bps:+.1f} bps) &nbsp;|&nbsp; 动态置信度: <b>{pred_conf}%</b> &nbsp;|&nbsp; CVD 卖量加压，阻挡假阳冲高</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="ai-banner-neutral">🟡 AI 多周期集成策略研判: 震荡中性 (NEUTRAL / RANGE) &nbsp;|&nbsp; Chainlink 现价: <b>${oracle_val:,.2f}</b> (基差平贴 {premium_bps:+.1f} bps) &nbsp;|&nbsp; 动态置信度: <b>{pred_conf}%</b> &nbsp;|&nbsp; 双向交错自然金融波浪</div>', unsafe_allow_html=True)

        col_k1, col_k2, col_k3, col_k4, col_k5, col_k6 = st.columns(6)
        col_k1.metric("标的 (Symbol)", "BTC-USDT-SWAP", "5m永续")
        col_k2.metric("最新合约收盘 (Close)", f"${last_price:,.2f}", f"{price_chg}%")
        col_k3.metric("Chainlink 现货预言机", f"${oracle_val:,.2f}", f"基差 {premium_bps:+.1f} bp")
        col_k4.metric("AI 向右走势预测", f"{pred_dir}", f"置信度 {pred_conf}%")
        col_k5.metric("OKX CVD 累计量差", f"{cvd_str}", "实盘订单流净势")
        col_k6.metric("最后同步 K线时刻", f"{str(last_bar['timestamp'])[-8:]}", "实时数据流")

        st.markdown("---")

        # 100% 页面宽度全部留给巨幕图表，清晰无比，不再挤瘪
        fig_live_fut = plot_live_and_future_candlesticks(df_live, future_df)
        render_plotly(fig_live_fut)

        st.markdown("#### 🎯 6分钟实盘收盘对冲与在线误差对齐跟踪日志 (Prediction vs Actual Audit Trail)")
        df_comp = st.session_state["tuner"].get_recent_comparison_log(limit=10)
        if not df_comp.empty:
            render_dataframe(df_comp)
        else:
            st.info("💡 暂无有效模拟交易日志。开启上方自动总闸，收立下一根 5m 新线将自动记入对冲审计表！")

    # =============================================================
    # TAB 2: 🎮 ⚡ OKX 5m 模拟盘全托管自动化交易指挥舱
    # =============================================================
    with tab_trade:
        st.markdown("### 🎮 OKX REST v5 模拟盘 5分钟高频全托管量化下单指挥舱 (`x-simulated-trading: 1`)")
        st.info("💡 本选项卡独立于 K 线大图，专为您提供最纯净舒适的 OKX 模拟盘交易控制体验。无需人工计算价格与张数，一键启停，策略在每收立 5m 新线后自动按照近期最佳期望挂放 Maker 限价开多/开空，并同步落盘至 `paper_trading_orders` 库！")

        col_left_bot, col_right_audit = st.columns([1.0, 1.15])

        with col_left_bot:
            st.markdown("#### 🤖 5m 周期高频全托管下单总闸 (AUTONOMOUS MASTER SWITCH)")
            auto_trade_enabled = st.checkbox(
                "🟢 开启 OKX 5m 周期高频全托管量化下单总闸 (AUTONOMOUS PAPER TRADING ON)",
                value=True,
                help="勾选时，每收 5m 闭线推断出新多空主导信号后，自动测算真实波动风险杠杆与进位开仓，零人工干预。"
            )

            if auto_trade_enabled:
                st.markdown('<div class="bot-active-card">🟢 5m 高频全自动量化限价挂单总闸处于自动托管开启状态</div>', unsafe_allow_html=True)
                last_order_ts = st.session_state.get("last_auto_order_ts", 0)
                if last_ts_val > last_order_ts and pred_dir in ["UP", "DOWN"]:
                    real_vol_now = float(df_live["realized_vol"].iloc[-1]) if "realized_vol" in df_live.columns else 0.002
                    with st.spinner("🤖 正在自动量度风控水平、测算张数并挂放 Maker 限价仓..."):
                        ord_res = st.session_state["trader"].execute_autonomous_step(
                            pred_dir=pred_dir,
                            last_close=last_price,
                            avail_usdt=10000.0,
                            realized_vol=real_vol_now
                        )
                        st.session_state["last_auto_order_ts"] = last_ts_val
                        if ord_res["status"] == "success":
                            st.toast(f"🎉 成功发出一单托管挂盘！单号: {ord_res['order_id']}")

            st.markdown("---")
            st.markdown("#### 🔐 授权凭据安全载入 (纯 ASCII 自动过滤/防中英文回车乱码)")
            in_k = st.text_input("OKX v5 模拟 API Key", value=st.session_state["trader"].api_key, type="password")
            in_s = st.text_input("OKX v5 模拟 Secret Key", value=st.session_state["trader"].secret_key, type="password")
            in_p = st.text_input("OKX v5 模拟 Passphrase (口令)", value=st.session_state["trader"].passphrase, type="password")
            st.session_state["trader"].update_credentials(in_k, in_s, in_p)

            col_test_btn1, col_test_btn2 = st.columns(2)
            with col_test_btn1:
                if st.button("🔗 测试连接及可用 USDT", width="stretch"):
                    with st.spinner("验证 OKX 模拟接入..."):
                        res_bal = st.session_state["trader"].test_connection_and_balance()
                        if res_bal["status"] == "success":
                            st.success(f"✅ 模拟连通成功! 可用权益: ${res_bal['avail_usdt']:,.2f} USDT")
                        else:
                            st.warning(f"💡 连接返回: {res_bal['msg']}")
            with col_test_btn2:
                if st.button("🚀 测试手发一手 Limit 单", width="stretch"):
                    res_test_ord = st.session_state["trader"].place_limit_order_with_tpsl(
                        side="buy" if pred_dir == "UP" else "sell",
                        limit_price=round(last_price * 0.9998, 1) if pred_dir == "UP" else round(last_price * 1.0002, 1),
                        size_contracts=1,
                        leverage=3.0,
                        take_profit_price=round(last_price * 1.006, 1),
                        stop_loss_price=round(last_price * 0.997, 1)
                    )
                    if res_test_ord["status"] == "success":
                        st.success(f"✅ 限价挂仓已送出! 订单号: `{res_test_ord['order_id']}`")
                    else:
                        st.warning(f"💡 订单反馈: {res_test_ord['msg']}")

            st.markdown("---")
            st.markdown("#### 📡 OKX API 原生接口请求日志报文 (RAW API Log)")
            st.code(st.session_state["trader"].last_raw_response, language="json")

        with col_right_audit:
            st.markdown("#### 📜 模拟实战单永久审计流水 (Paper Trading Orders Audit Log)")
            st.caption("所有开多、做空及自管止盈止损成交流水被自动久存进 SQLite `okx_history/bars.db -> paper_trading_orders` 库及本地 CSV。可以极直观地结合实际价格对比进行策略参对！")
            df_ord_logs = st.session_state["trader"].get_order_audit_logs(limit=18)
            if not df_ord_logs.empty:
                render_dataframe(df_ord_logs)
            else:
                st.info("💡 暂无成单流水。保持上方【全自动总闸】开启，下一时间新 K线生成买卖动作即刻记录！")

    # =============================================================
    # TAB 3: 🟢 🗄️ OKX 库 6大主表探针、深向早追溯与回测专场
    # =============================================================
    with tab_db_bt:
        st.markdown("### 🗄️ OKX 数据库 (`okx_history/bars.db`) 6大核心表探针、向早前历史补足与全域真实减费回测")
        
        sub_view = st.radio(
            "选择查看工作台",
            options=[
                "🗄️ 1. SQLite 数据库 6 大核心表探针 (含模拟交易库)",
                "📥 2. OKX `/history-candles` 深度向早年回溯及一键重训",
                "📈 3. 0.04% 手续费实际合约长期回测评估与对撞审计"
            ],
            horizontal=True
        )

        if "SQLite" in sub_view:
            st.markdown("#### 🔍 检视存放于项目根目录下 `okx_history/bars.db` 内部的 6 大真实表数据")
            if db_path.exists():
                try:
                    with sqlite3.connect(db_path, timeout=10.0) as conn:
                        table_sel = st.selectbox("选择要检视的目标数据库表", options=[
                            "paper_trading_orders (5m模拟高频发单与止损止盈全息表)",
                            "meta (K线各周期与数量时段监控表)",
                            "ohlcv (BTC合约 K线单据与CVD表)",
                            "chainlink_prices (去中心化预言机定价参考表)",
                            "prediction_history (AI推断及每6分钟闭平收单核平表)",
                            "funding (多空多空心态资金费率表)"
                        ])
                        
                        if "paper_trading" in table_sel:
                            df_pto = pd.read_sql_query("SELECT * FROM paper_trading_orders ORDER BY ts_created DESC LIMIT 35", conn)
                            if not df_pto.empty:
                                render_dataframe(df_pto)
                            else:
                                st.info("paper_trading_orders 暂未存盘单据。开启自动交易总闸一手便自动建立归档！")

                        elif "meta" in table_sel:
                            df_m = pd.read_sql_query("SELECT * FROM meta", conn)
                            if not df_m.empty:
                                df_m["ts_min_str"] = pd.to_datetime(df_m["ts_min"], unit="s")
                                df_m["ts_max_str"] = pd.to_datetime(df_m["ts_max"], unit="s")
                                render_dataframe(df_m)
                            else:
                                st.info("meta 表无记录")

                        elif "ohlcv" in table_sel:
                            df_o = pd.read_sql_query("SELECT ts, open, high, low, close, vol, buy_vol, sell_vol, cvd FROM ohlcv WHERE symbol='BTC-USDT-SWAP' AND bar='5m' ORDER BY ts DESC LIMIT 35", conn)
                            if not df_o.empty:
                                df_o["timestamp"] = pd.to_datetime(df_o["ts"], unit="s")
                                render_dataframe(df_o[["timestamp", "open", "high", "low", "close", "vol", "buy_vol", "sell_vol", "cvd"]])
                            else:
                                st.info("ohlcv 无记录")

                        elif "chainlink" in table_sel:
                            df_cl = pd.read_sql_query("SELECT ts, price, round_id FROM chainlink_prices WHERE symbol='BTC/USD' ORDER BY ts DESC LIMIT 35", conn)
                            if not df_cl.empty:
                                df_cl["timestamp"] = pd.to_datetime(df_cl["ts"], unit="s")
                                render_dataframe(df_cl[["timestamp", "price", "round_id"]])
                            else:
                                st.info("💡 `chainlink_prices` 暂未存入数据。每 6分钟自动同步生效后即存盘。")

                        elif "prediction" in table_sel:
                            df_pr = pd.read_sql_query("SELECT target_ts, pred_ts, pred_close, pred_dir, pred_prob, actual_close, is_correct, residual FROM prediction_history ORDER BY target_ts DESC LIMIT 35", conn)
                            if not df_pr.empty:
                                df_pr["target_time"] = pd.to_datetime(df_pr["target_ts"], unit="s")
                                df_pr["pred_time"] = pd.to_datetime(df_pr["pred_ts"], unit="s")
                                render_dataframe(df_pr[["target_time", "pred_dir", "pred_prob", "pred_close", "actual_close", "residual", "is_correct"]])
                            else:
                                st.info("💡 `prediction_history` 暂无收单对照记录。")

                        elif "funding" in table_sel:
                            df_fun = pd.read_sql_query("SELECT ts, rate FROM funding WHERE symbol='BTC-USDT-SWAP' ORDER BY ts DESC LIMIT 35", conn)
                            if not df_fun.empty:
                                df_fun["timestamp"] = pd.to_datetime(df_fun["ts"], unit="s")
                                render_dataframe(df_fun[["timestamp", "rate"]])
                            else:
                                st.info("funding 表无记录")
                except Exception as e:
                    st.error(f"SQL 查询异常: {e}")
            else:
                st.warning("⚠️ 尚未检测到 `/okx_history/bars.db`。请直接将 okx_history 目录放至项目根目录下！")

        elif "history-candles" in sub_view:
            st.markdown("#### 📥 向早前年份挖掘并回抓 OKX `/api/v5/market/history-candles` 深度历史 K线")
            st.info("系统调用 OKX 双主域名自动查阅数据库已有起点 (`ts_min`)，从该时间向更早古老岁月回溯采集行，直接导入 sqlite ohlcv 表！")
            
            col_bf1, col_bf2 = st.columns(2)
            with col_bf1:
                pages_to_fill = st.slider("往早前年限回落页数 (每页100根早年K线)", min_value=1, max_value=30, value=5)
                if st.button("🚀 启动向早前深度历史抓取 (/history-candles)", key="backfill_tab3_btn", width="stretch", type="primary"):
                    with st.spinner(f"正在往早期年份回溯提取 {pages_to_fill} 页合规 K线 ..."):
                        inserted = st.session_state["fetcher"].backfill_earlier_history_okx(max_pages=pages_to_fill)
                        st.success(f"🎉 成功调回早年 K线: {inserted:,} 笔！同步核校 DB `meta`。")
            with col_bf2:
                st.markdown("#### 🧠 自适应对数损失重权建树 (`AdaptiveEnsemble`)")
                if st.button("🚀 强制启动一键多模型集成自调重训", key="train_tab3_btn", width="stretch"):
                    config_mgr = get_config()
                    runner = PipelineRunner(config_mgr)
                    res = runner.run_all(model_type=model_choice)
                    st.session_state["last_results"] = res
                    st.success("🎉 全期权重重分配建树完成！优化后权值落入 `models_saved/`")

        else:
            st.markdown("#### 📈 扣去 0.04% 手续费与滑点条件下的实盘合规长窗组合绩效表")
            res = st.session_state.get("last_results", None)
            if res and "backtest" in res:
                bt = res["backtest"]
                metrics = bt["metrics"]
                equity_df = bt["equity_df"]
                trades_df = bt["trades_df"]
                model_obj = res["model"]

                cols_r = st.columns(6)
                cols_r[0].metric("组合回报率", f"{metrics.get('total_return_pct', 0)} %")
                cols_r[1].metric("夏普比率 (Sharpe)", f"{metrics.get('sharpe_ratio', 0)}")
                cols_r[2].metric("索提诺比率 (Sortino)", f"{metrics.get('sortino_ratio', 0)}")
                cols_r[3].metric("最大回撤 (Max DD)", f"{metrics.get('max_drawdown_pct', 0)} %")
                cols_r[4].metric("多空成单胜率", f"{metrics.get('win_rate_pct', 0)} %")
                cols_r[5].metric("总成交笔数", f"{metrics.get('total_trades', 0)} 笔")

                st.markdown("---")
                col_left, col_right = st.columns([1.65, 1.0])
                with col_left:
                    fig_eq = plot_equity_curve(
                        equity_df,
                        trades_df,
                        title=f"自适应集成策略组合权益 ({model_choice.upper()}) vs BTC 自然现货持仓"
                    )
                    render_plotly(fig_eq)
                with col_right:
                    df_imp = model_obj.get_feature_importance()
                    if not df_imp.empty:
                        fig_imp = plot_feature_importance(df_imp, top_n=14)
                        render_plotly(fig_imp)
                    else:
                        st.info("改模型结构暂不输出树特征排行。")

                st.markdown("#### 📜 永续策略历史多空实盘进出流水明细")
                if not trades_df.empty:
                    render_dataframe(trades_df.tail(20))
                else:
                    st.info("当前数据段内暂无单据。")
            else:
                st.info("👆 点击选项卡 2 中或者上方【🚀 强制启动一键多模型集成自调重训】即可直接测算全息行情下的实际减费战报！")


if __name__ == "__main__":
    render_dashboard()
