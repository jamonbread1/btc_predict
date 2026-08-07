"""UI tab: data system / smoke / history."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.ui.dashboard_helpers import db_meta_summary, render_dataframe


def _tab_data():
    st.markdown('<div class="section-title">数据与系统</div>', unsafe_allow_html=True)
    db_path = Path("okx_history/bars.db")
    st.markdown(
        f'<div class="panel-card">数据库：{db_meta_summary(db_path)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### ① OKX 接口自检")
    if st.button("运行接口冒烟测试", use_container_width=True, key="btn_smoke"):
        import requests
        from datetime import timezone

        headers = {"User-Agent": "btc-predict-ui/1.0"}
        base = "https://www.okx.com"
        checks = []

        def check(name, path, params):
            try:
                r = requests.get(f"{base}{path}", params=params, headers=headers, timeout=8)
                j = r.json()
                ok = r.status_code == 200 and j.get("code") == "0"
                n = len(j.get("data") or [])
                checks.append({"接口": name, "结果": "✓ PASS" if ok else "✗ FAIL", "详情": f"HTTP {r.status_code} n={n}"})
            except Exception as e:
                checks.append({"接口": name, "结果": "✗ FAIL", "详情": str(e)})

        with st.spinner("检测中…"):
            check("candles", "/api/v5/market/candles", {"instId": "BTC-USDT-SWAP", "bar": "5m", "limit": "5"})
            check("history-candles", "/api/v5/market/history-candles", {"instId": "BTC-USDT-SWAP", "bar": "5m", "limit": "5"})
            check("instruments", "/api/v5/public/instruments", {"instType": "SWAP", "instId": "BTC-USDT-SWAP"})
            after = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
            check(
                "history@2020",
                "/api/v5/market/history-candles",
                {"instId": "BTC-USDT-SWAP", "bar": "5m", "limit": "3", "after": str(after)},
            )
        st.session_state["smoke_results"] = checks

    if st.session_state.get("smoke_results"):
        render_dataframe(pd.DataFrame(st.session_state["smoke_results"]))

    st.markdown("#### ② 历史数据回填")
    st.caption("自动连续拉取至约 2019-12-16。全量可能需十余分钟，请保持页面打开。")
    h1, h2 = st.columns(2)
    with h1:
        if st.button("一键回填到 2019", type="primary", use_container_width=True, key="btn_ensure"):
            with st.spinner("回填中，请勿关闭…"):
                try:
                    n = st.session_state["fetcher"].ensure_history()
                    st.session_state["history_job_msg"] = f"完成，新写入约 {n:,} 行"
                    st.success(st.session_state["history_job_msg"])
                except Exception as e:
                    st.error(str(e))
    with h2:
        pages = st.number_input("或仅回填 N 页（每页100根）", 1, 50, 5, key="pages_fill")
        if st.button("有限页回填", use_container_width=True, key="btn_pages"):
            with st.spinner("回填中…"):
                try:
                    n = st.session_state["fetcher"].backfill_earlier_history_okx(max_pages=int(pages))
                    st.success(f"写入 {n:,} 行")
                except Exception as e:
                    st.error(str(e))

    if st.session_state.get("history_job_msg"):
        st.caption(st.session_state["history_job_msg"])

    st.markdown("#### ③ 手动同步一轮")
    if st.button("执行一次 6 分钟循环（同步·对账·预测）", use_container_width=True, key="btn_daemon"):
        with st.spinner("执行中…"):
            try:
                from src.pipeline.live_daemon import LiveDaemon
                res = LiveDaemon(interval_seconds=360, auto_backfill=False).run_cycle_once()
                st.session_state["last_daemon_res"] = res
                st.success(f"完成 · 记录数 {res.get('total_records', '—')}")
            except Exception as e:
                st.exception(e)

    st.markdown("#### ④ 库表快览")
    if db_path.exists():
        table = st.selectbox(
            "表",
            ["meta", "ohlcv", "prediction_history", "paper_trading_orders", "chainlink_prices", "funding"],
            key="db_table_sel",
        )
        try:
            with sqlite3.connect(db_path, timeout=8.0) as conn:
                if table == "meta":
                    df = pd.read_sql_query("SELECT * FROM meta", conn)
                elif table == "ohlcv":
                    df = pd.read_sql_query(
                        "SELECT ts, open, high, low, close, vol FROM ohlcv "
                        "WHERE symbol='BTC-USDT-SWAP' AND bar='5m' ORDER BY ts DESC LIMIT 40",
                        conn,
                    )
                    if not df.empty:
                        df["time"] = pd.to_datetime(df["ts"], unit="s")
                elif table == "prediction_history":
                    df = pd.read_sql_query(
                        "SELECT target_ts, pred_dir, pred_prob, pred_close, actual_close, residual, is_correct "
                        "FROM prediction_history ORDER BY target_ts DESC LIMIT 40",
                        conn,
                    )
                elif table == "paper_trading_orders":
                    df = pd.read_sql_query(
                        "SELECT * FROM paper_trading_orders ORDER BY ts_created DESC LIMIT 40", conn
                    )
                elif table == "chainlink_prices":
                    df = pd.read_sql_query(
                        "SELECT ts, price FROM chainlink_prices ORDER BY ts DESC LIMIT 40", conn
                    )
                else:
                    df = pd.read_sql_query(
                        "SELECT ts, rate FROM funding WHERE symbol='BTC-USDT-SWAP' ORDER BY ts DESC LIMIT 40",
                        conn,
                    )
            if df is not None and not df.empty:
                render_dataframe(df)
            else:
                st.caption("空表")
        except Exception as e:
            st.warning(f"查询: {e}")
    else:
        st.warning("请将 okx_history/bars.db 放到项目根目录，或先执行回填。")
