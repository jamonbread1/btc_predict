"""主盘实况：行情、预测、模拟发单。"""
from __future__ import annotations

import time
from datetime import datetime
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.utils.plots import plot_live_and_future_candlesticks
from src.ui.dashboard_helpers import render_dataframe, render_plotly


def _tab_live(n_future_bars: int | None = None, auto_6min: bool | None = None):
    # 主盘可直接改预测根数，改完立即作用于本页图表（无需整站刷新）
    n_future_bars = int(
        st.slider(
            "未来预测 K 线根数",
            min_value=3,
            max_value=18,
            value=int(st.session_state.get("n_future_bars", n_future_bars or 6)),
            step=3,
            key="live_n_future_bars",
            help="拖动后本页图表立即按新根数重算，无需整站刷新。",
        )
    )
    st.session_state["n_future_bars"] = n_future_bars

    if auto_6min is None:
        auto_6min = bool(st.session_state.get("auto_6min", True))

    # 更短轮询：5m K 线虽 5 分钟收盘，但 60～90 秒拉一次可更快对齐最新收盘
    sync_sec = int(st.session_state.get("live_sync_seconds", 90))
    now_ts = int(time.time())
    last_run = int(st.session_state.get("last_6min_run_ts", 0))
    if auto_6min and (now_ts - last_run >= sync_sec or last_run == 0):
        try:
            from src.pipeline.live_daemon import LiveDaemon

            res = LiveDaemon(interval_seconds=sync_sec, auto_backfill=False).run_cycle_once()
            st.session_state["last_6min_run_ts"] = now_ts
            st.session_state["last_daemon_res"] = res
        except Exception as e:
            st.warning(f"自动同步：{e}")

    # 轻量自动刷新（无第三方依赖）
    if auto_6min:
        remain = max(0, sync_sec - (now_ts - int(st.session_state.get("last_6min_run_ts", now_ts))))
        st.caption(f"自动同步已开启 · 间隔约 {sync_sec}s · 距下次约 {remain}s")
        st.markdown(
            f'<script>setTimeout(function(){{ window.parent.location.reload(); }}, {max(sync_sec, 60) * 1000});</script>',
            unsafe_allow_html=True,
        )

    fetcher = st.session_state.get("fetcher")
    if fetcher is None:
        st.error("行情引擎未初始化，请检查日志后重启")
        return
    with st.spinner("同步行情…"):
        try:
            df_live = fetcher.update_and_merge_to_local()
        except Exception as e:
            st.error(f"拉行情失败：{e}")
            return

    tuner = st.session_state.get("tuner")
    if tuner is not None:
        try:
            tuner.evaluate_all_pending_predictions(df_live)
        except Exception as e:
            st.warning(f"预测结算：{e}")

    if df_live is None or df_live.empty:
        st.warning("暂无行情数据")
        return

    try:
        gap_info = fetcher.detect_recent_gaps(lookback_hours=12)
        miss = int(gap_info.get("missing_bars") or 0)
        if miss > 0:
            st.warning(
                f"近 12 小时检测到约 {miss} 根 5m K 线缺失，已自动尝试补齐。"
                f"若仍与 CoinGlass/币安不一致，请到「数据系统」执行历史回填。"
            )
        else:
            st.caption(
                f"近 12 小时 K 线完整 · 本地共 {len(df_live):,} 根 · "
                f"主图展示最近 180 根（约 15 小时）"
            )
    except Exception:
        pass

    last_bar = df_live.iloc[-1]
    last_price = float(last_bar["close"])
    st.session_state["last_live_price"] = last_price
    last_ts_val = int(pd.to_datetime(last_bar["timestamp"]).timestamp())
    prev = float(df_live.iloc[-2]["close"]) if len(df_live) > 1 else last_price
    price_chg = round((last_price - prev) / (prev + 1e-9) * 100.0, 3)

    try:
        oracle = st.session_state.get("oracle")
        if oracle is not None:
            oracle_df = oracle.sync_and_store(ref_ts=last_ts_val, ref_price=last_price)
            oracle_val = (
                float(oracle_df["price"].iloc[0])
                if oracle_df is not None and not oracle_df.empty
                else last_price * 0.9998
            )
        else:
            oracle_val = last_price * 0.9998
        if oracle_val < 1000:
            oracle_val = last_price
            premium_bps = 0.0
        else:
            premium_bps = (last_price - oracle_val) / (oracle_val + 1e-9) * 10000.0
            if abs(premium_bps) > 300:
                premium_bps = 0.0
    except Exception:
        oracle_val, premium_bps = last_price * 0.9998, 0.0

    future_df = pd.DataFrame()
    try:
        fp = st.session_state.get("future_predictor")
        if fp is not None:
            future_df = fp.predict_future_candles(
                df_live, n_future_bars=n_future_bars, auto_warmup=True
            )
            if future_df is not None and not future_df.empty and tuner is not None:
                tuner.log_predictions(future_df, pred_time=int(time.time()))
    except Exception as e:
        st.error(f"预测异常：{e}")
        future_df = pd.DataFrame()

    if future_df is None:
        future_df = pd.DataFrame()

    pred_dir = future_df.iloc[0]["pred_dir"] if not future_df.empty else "NEUTRAL"
    pred_conf = float(future_df.iloc[0]["confidence"]) if not future_df.empty else 0.0
    is_bull = bool(future_df.iloc[0].get("is_bull_trap", False)) if not future_df.empty else False
    is_bear = bool(future_df.iloc[0].get("is_bear_trap", False)) if not future_df.empty else False
    trap_reason = str(future_df.iloc[0].get("trap_reason", "")) if not future_df.empty else ""
    has_cvd = "cvd" in df_live.columns and not (df_live["cvd"] == 0).all()
    cvd_str = f"{df_live['cvd'].iloc[-1]:,.1f}" if has_cvd else "—"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("合约价格", f"${last_price:,.1f}", f"{price_chg}%")
    c2.metric("预言机", f"${oracle_val:,.1f}", f"{premium_bps:+.1f} bp")
    c3.metric("AI 方向", f"{pred_dir}", f"{pred_conf}%")
    c4.metric("CVD", cvd_str)

    if is_bull:
        st.markdown(
            f'<div class="ai-trap-warning">诱多警报 · {escape(trap_reason)}</div>',
            unsafe_allow_html=True,
        )
    elif is_bear:
        st.markdown(
            f'<div class="ai-trap-warning">反追空锁 · {escape(trap_reason)}</div>',
            unsafe_allow_html=True,
        )

    if pred_dir == "UP":
        st.markdown(
            f'<div class="ai-banner-up">看多 UP · 置信 {pred_conf}% · 基差 {premium_bps:+.1f} bps · 预测 {n_future_bars} 根</div>',
            unsafe_allow_html=True,
        )
    elif pred_dir == "DOWN":
        st.markdown(
            f'<div class="ai-banner-down">看空 DOWN · 置信 {pred_conf}% · 基差 {premium_bps:+.1f} bps · 预测 {n_future_bars} 根</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="ai-banner-neutral">震荡 NEUTRAL · 置信 {pred_conf}% · 预测 {n_future_bars} 根</div>',
            unsafe_allow_html=True,
        )

    fig = plot_live_and_future_candlesticks(df_live, future_df, n_hist_bars=180)
    render_plotly(fig)

    trader = st.session_state.get("trader")
    with st.expander("模拟盘托管（完整功能见「模拟盘下单」页）", expanded=False):
        on = st.toggle(
            "开启自动发单总闸",
            value=bool(st.session_state.get("autonomous_on", False)),
            key="auto_trade_toggle",
        )
        st.session_state["autonomous_on"] = on
        if on:
            st.markdown(
                '<span class="status-on">● 已开启 · 需通过置信度/成本/冷却过滤后才发单</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-off">○ 关闭 · 仅观察</span>',
                unsafe_allow_html=True,
            )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("测试发单", key="live_test_order") and trader is not None:
                rv = float(df_live["close"].pct_change().tail(12).std() or 0.002)
                res = trader.execute_autonomous_step(
                    pred_dir=pred_dir if pred_dir in ("UP", "DOWN") else "UP",
                    last_close=last_price,
                    avail_usdt=10000.0,
                    realized_vol=rv,
                    confidence=float(pred_conf) if pred_conf else 55.0,
                    expected_move=float(np.clip(rv * 1.2, 0.0004, 0.004)),
                    skip_cost_check=True,
                    skip_signal_filters=True,
                )
                st.session_state["last_trade_res"] = res
                st.success(res.get("msg", res.get("order_id", str(res))))
        with b2:
            if st.button("刷新订单", key="live_refresh_orders"):
                st.session_state["refresh_orders"] = True

        if (
            trader is not None
            and on
            and pred_dir in ("UP", "DOWN")
            and now_ts - st.session_state.get("last_auto_trade_ts", 0) >= 300
        ):
            rv = float(df_live["close"].pct_change().tail(12).std() or 0.002)
            auto_res = trader.execute_autonomous_step(
                pred_dir=pred_dir,
                last_close=last_price,
                avail_usdt=10000.0,
                realized_vol=rv,
                confidence=float(pred_conf) if pred_conf else 55.0,
                expected_move=float(np.clip(rv * 1.2, 0.0004, 0.004)),
                skip_cost_check=False,
                skip_signal_filters=False,
            )
            st.session_state["last_auto_trade_ts"] = now_ts
            st.session_state["last_trade_res"] = auto_res
            if auto_res.get("status") == "skipped":
                st.info(auto_res.get("msg", "已跳过开仓"))
            elif auto_res.get("status") == "success":
                st.success(auto_res.get("msg", "发单成功"))

        if trader is not None:
            try:
                orders = trader.get_order_audit_logs(limit=8)
                if orders is not None and not orders.empty:
                    render_dataframe(orders)
            except Exception as e:
                st.caption(f"订单列表：{e}")

    st.markdown('<div class="section-title">对账记录</div>', unsafe_allow_html=True)
    if tuner is not None:
        try:
            df_comp = tuner.get_recent_comparison_log(limit=12)
            if df_comp is not None and not df_comp.empty:
                render_dataframe(df_comp)
                csv_path = tuner.export_audit_trail_to_csv()
                if csv_path.exists():
                    with open(csv_path, "r", encoding="utf-8-sig") as f:
                        st.download_button(
                            "下载审计 CSV",
                            data=f.read(),
                            file_name=f"audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                        )
            else:
                st.caption("暂无对账。同步几轮后自动出现。")
        except Exception as e:
            st.caption(f"对账：{e}")
    else:
        st.caption("Tuner 未初始化")
