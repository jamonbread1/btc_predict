"""UI tab: data system / smoke / history."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data.backfill_job import HistoryBackfillJob
from src.ui.dashboard_helpers import db_meta_summary, render_dataframe


def _tab_data(db_path: Path | None = None):
    st.markdown('<div class="section-title">数据与系统</div>', unsafe_allow_html=True)
    if db_path is None:
        db_path = Path("okx_history/bars.db")
    else:
        db_path = Path(db_path)
    st.markdown(
        f'<div class="panel-card">数据库：{db_meta_summary(db_path)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### ① OKX 接口自检")
    if st.button("自检并同步资金费率 funding", use_container_width=True, key="btn_sync_funding"):
        try:
            fetcher = st.session_state.get("fetcher")
            if fetcher is None:
                st.error("fetcher 未初始化")
            else:
                with st.spinner("从 OKX 公开接口拉取 funding-rate-history…"):
                    res = fetcher.ensure_and_sync_funding(max_pages=30)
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
                "funding-rate-history",
                "/api/v5/public/funding-rate-history",
                {"instId": "BTC-USDT-SWAP", "limit": "5"},
            )
        st.session_state["smoke_results"] = checks
        render_dataframe(pd.DataFrame(checks))

    st.markdown("#### ② 历史回填（后台异步）")
    st.caption("自动回填至约 2019-12。任务在后台线程运行，可切换其它页签；OKX 单页 100 根串行拉取。")

    job = HistoryBackfillJob.get("main")
    status = job.get_status()

    b1, b2, b3 = st.columns(3)
    with b1:
        start_clicked = st.button(
            "开始后台回填",
            type="primary",
            use_container_width=True,
            key="btn_backfill",
            disabled=status.get("state") == "running",
        )
    with b2:
        cancel_clicked = st.button(
            "取消回填",
            use_container_width=True,
            key="btn_backfill_cancel",
            disabled=status.get("state") != "running",
        )
    with b3:
        refresh_clicked = st.button("刷新进度", use_container_width=True, key="btn_backfill_refresh")

    if start_clicked:
        fetcher = st.session_state.get("fetcher")
        if fetcher is None:
            st.error("fetcher 未初始化")
        else:
            ok = job.start(fetcher, rate_limit_s=0.03)
            if ok:
                st.success("已在后台启动，可去其它页签操作")
                st.rerun()
            else:
                st.warning("已有回填任务在运行")

    if cancel_clicked:
        job.request_cancel()
        st.info("已请求取消，当前页写完后停止")
        st.rerun()

    if refresh_clicked:
        st.rerun()

    status = job.get_status()
    state = status.get("state", "idle")
    if state == "running":
        st.progress(min(0.99, status.get("page", 0) / 7000.0))
        st.info(
            f"🔄 后台运行中 · page={status.get('page')} · 新增={status.get('total_inserted')} · "
            f"最早={status.get('oldest_iso') or '—'} · "
            f"{status.get('pages_per_sec')} 页/s · ETA~{status.get('eta_min')} 分钟 · "
            f"已用 {status.get('elapsed_s')}s"
        )
        st.caption("可切换到其它页签；回到本页点「刷新进度」查看最新状态。任务在后台线程继续。")
    elif state == "done":
        st.success(status.get("message") or "回填完成")
    elif state == "cancelled":
        st.warning(status.get("message") or "已取消")
    elif state == "error":
        st.error(status.get("message") or status.get("error") or "失败")
    else:
        st.caption("状态：空闲。点击「开始后台回填」后可切换页签。")

    st.markdown("#### ③ 库表预览")
    if db_path.exists():
        table = st.selectbox(
            "表",
            ["meta", "ohlcv", "prediction_history", "paper_trading_orders", "chainlink_prices", "funding"],
            key="db_table",
        )
        try:
            with sqlite3.connect(str(db_path), timeout=5.0) as conn:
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
