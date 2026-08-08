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
    if st.button("自检并同步资金费率 funding", use_container_width=True, key="btn_sync_funding"):
        try:
            with st.spinner("从 OKX 公开接口拉取 funding-rate-history…"):
                res = st.session_state["fetcher"].ensure_and_sync_funding(max_pages=30)
            st.json(res)
            if res.get("status") == "ok":
                st.success(res.get("msg", "完成"))
            else:
                st.warning(str(res.get("msg", res)))
        except Exception as e:
            st.exception(e)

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
            check(
                "funding-rate",
                "/api/v5/public/funding-rate",
                {"instId": "BTC-USDT-SWAP"},
            )
        st.session_state["smoke_results"] = checks

    if st.session_state.get("smoke_results"):
        render_dataframe(pd.DataFrame(st.session_state["smoke_results"]))

    st.markdown("#### ② 历史回填")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("一键回填到约 2019", use_container_width=True, key="btn_hist_full"):
            try:
                with st.spinner("回填中，保持页面打开…"):
                    n = st.session_state["fetcher"].ensure_history()
                st.success(f"ensure_history 完成，本轮写入相关={n}")
            except Exception as e:
                st.exception(e)
    with c2:
        pages = st.number_input("有限页回填", 1, 500, 20, key="bf_pages")
        if st.button("有限页回填", use_container_width=True, key="btn_hist_pages"):
            try:
                n = st.session_state["fetcher"].backfill_earlier_history_okx(max_pages=int(pages))
                st.success(f"写入约 {n} 行")
            except Exception as e:
                st.exception(e)

    st.markdown("#### ③ 库表预览")
    if db_path.exists():
        table = st.selectbox(
            "表",
            ["meta", "ohlcv", "prediction_history", "paper_trading_orders", "chainlink_prices", "funding"],
            key="db_table",
        )
        try:
            with sqlite3.connect(db_path, timeout=5.0) as conn:
                if table == "meta":
                    df = pd.read_sql_query("SELECT * FROM meta", conn)
                elif table == "ohlcv":
                    df = pd.read_sql_query(
                        "SELECT ts, open, high, low, close, vol FROM ohlcv WHERE symbol='BTC-USDT-SWAP' AND bar='5m' ORDER BY ts DESC LIMIT 40",
                        conn,
                    )
                elif table == "prediction_history":
                    df = pd.read_sql_query(
                        "SELECT * FROM prediction_history ORDER BY target_ts DESC LIMIT 40", conn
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
                    cols = [r[1] for r in conn.execute("PRAGMA table_info(funding)").fetchall()]
                    if not cols:
                        df = pd.DataFrame({"msg": ["funding 表不存在，请点「自检并同步资金费率」"]})
                    else:
                        ts_col = "ts" if "ts" in cols else ("timestamp" if "timestamp" in cols else cols[0])
                        rate_col = "rate" if "rate" in cols else ("funding_rate" if "funding_rate" in cols else None)
                        if rate_col is None:
                            df = pd.read_sql_query(f"SELECT * FROM funding ORDER BY {ts_col} DESC LIMIT 40", conn)
                        else:
                            sym_filter = "WHERE symbol='BTC-USDT-SWAP'" if "symbol" in cols else ""
                            df = pd.read_sql_query(
                                f"SELECT {ts_col} AS ts, {rate_col} AS rate FROM funding {sym_filter} ORDER BY {ts_col} DESC LIMIT 40",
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
