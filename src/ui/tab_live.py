"""UI tab: live monitor & paper trading."""
from __future__ import annotations

import time
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from src.utils.plots import plot_live_and_future_candlesticks
from src.ui.dashboard_helpers import render_dataframe, render_plotly


def _tab_live(n_future_bars: int | None = None, auto_6min: bool | None = None):
    if n_future_bars is None:
        n_future_bars = int(st.session_state.get("n_future_bars", 6))
    if auto_6min is None:
        auto_6min = bool(st.session_state.get("auto_6min", True))

    now_ts = int(time.time())
    last_run = st.session_state.get("last_6min_run_ts", 0)
    if auto_6min and (now_ts - last_run >= 360 or last_run == 0):
        try:
            from src.pipeline.live_daemon import LiveDaemon
            res = LiveDaemon(interval_seconds=360, auto_backfill=False).run_cycle_once()
            st.session_state["last_6min_run_ts"] = now_ts
            st.session_state["last_daemon_res"] = res
        except Exception as e:
            st.warning(f"auto sync: {e}")

    fetcher = st.session_state.get("fetcher")
    if fetcher is None:
        st.error("fetcher not ready")
        return
    with st.spinner("sync..."):
        df_live = fetcher.update_and_merge_to_local()

    tuner = st.session_state.get("tuner")
    if tuner is not None:
        try:
            tuner.evaluate_all_pending_predictions(df_live)
        except Exception as e:
            st.warning(f"settle: {e}")

    if df_live is None or df_live.empty:
        st.warning("no market data")
        return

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
            future_df = fp.predict_future_candles(df_live, n_future_bars=n_future_bars, auto_warmup=True)
            if future_df is not None and not future_df.empty and tuner is not None:
                tuner.log_predictions(future_df, pred_time=int(time.time()))
    except Exception as e:
        st.error(f"predict: {e}")
        future_df = pd.DataFrame()

    if future_df is None:
        future_df = pd.DataFrame()

    pred_dir = future_df.iloc[0]["pred_dir"] if not future_df.empty else "NEUTRAL"
    pred_conf = future_df.iloc[0]["confidence"] if not future_df.empty else 0.0
    is_bull = bool(future_df.iloc[0].get("is_bull_trap", False)) if not future_df.empty else False
    is_bear = bool(future_df.iloc[0].get("is_bear_trap", False)) if not future_df.empty else False
    trap_reason = str(future_df.iloc[0].get("trap_reason", "")) if not future_df.empty else ""
    has_cvd = "cvd" in df_live.columns and not (df_live["cvd"] == 0).all()
    cvd_str = f"{df_live['cvd'].iloc[-1]:,.1f}" if has_cvd else "-"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Price", f"${last_price:,.1f}", f"{price_chg}%")
    c2.metric("Oracle", f"${oracle_val:,.1f}", f"{premium_bps:+.1f} bp")
    c3.metric("AI", f"{pred_dir}", f"{pred_conf}%")
    c4.metric("CVD", cvd_str)

    if is_bull:
        st.markdown(f'<div class="ai-trap-warning">trap long · {escape(trap_reason)}</div>', unsafe_allow_html=True)
    elif is_bear:
        st.markdown(f'<div class="ai-trap-warning">trap short · {escape(trap_reason)}</div>', unsafe_allow_html=True)

    if pred_dir == "UP":
        st.markdown(f'<div class="ai-banner-up">UP · conf {pred_conf}% · basis {premium_bps:+.1f} bps</div>', unsafe_allow_html=True)
    elif pred_dir == "DOWN":
        st.markdown(f'<div class="ai-banner-down">DOWN · conf {pred_conf}% · basis {premium_bps:+.1f} bps</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="ai-banner-neutral">NEUTRAL · conf {pred_conf}%</div>', unsafe_allow_html=True)

    fig = plot_live_and_future_candlesticks(df_live, future_df)
    render_plotly(fig)

    trader = st.session_state.get("trader")
    with st.expander("Paper trade", expanded=False):
        on = st.toggle("Auto order", value=bool(st.session_state.get("autonomous_on", False)), key="auto_trade_toggle")
        st.session_state["autonomous_on"] = on

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Test order") and trader is not None:
                rv = float(df_live["close"].pct_change().tail(12).std() or 0.002)
                res = trader.execute_autonomous_step(
                    pred_dir=pred_dir if pred_dir in ("UP", "DOWN") else "UP",
                    last_close=last_price,
                    avail_usdt=10000.0,
                    realized_vol=rv,
                    confidence=float(pred_conf) if pred_conf else 55.0,
                    skip_cost_check=True,
                )
                st.session_state["last_trade_res"] = res
                st.success(res.get("msg", res.get("order_id", str(res))))
        with b2:
            if st.button("Refresh orders"):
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
                skip_cost_check=False,
            )
            st.session_state["last_auto_trade_ts"] = now_ts
            st.session_state["last_trade_res"] = auto_res
            if auto_res.get("status") == "skipped":
                st.info(auto_res.get("msg", "skipped"))

        if trader is not None:
            try:
                orders = trader.get_order_audit_logs(limit=8)
                if orders is not None and not orders.empty:
                    render_dataframe(orders)
            except Exception as e:
                st.caption(f"orders: {e}")

    st.markdown('<div class="section-title">Audit</div>', unsafe_allow_html=True)
    if tuner is not None:
        try:
            df_comp = tuner.get_recent_comparison_log(limit=12)
            if df_comp is not None and not df_comp.empty:
                render_dataframe(df_comp)
                csv_path = tuner.export_audit_trail_to_csv()
                if csv_path.exists():
                    with open(csv_path, "r", encoding="utf-8-sig") as f:
                        st.download_button(
                            "Download audit CSV",
                            data=f.read(),
                            file_name=f"audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                        )
            else:
                st.caption("no audit yet")
        except Exception as e:
            st.caption(f"audit: {e}")
    else:
        st.caption("tuner not ready")
