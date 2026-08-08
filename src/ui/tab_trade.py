"""模拟盘下单页签：密钥本地保存、余额、手动/自动发单、订单审计。"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.dashboard_helpers import render_dataframe
from src.utils.secrets_store import clear_okx_credentials, load_okx_credentials, save_okx_credentials


def _tab_trade():
    st.markdown('<div class="section-title">模拟盘下单</div>', unsafe_allow_html=True)
    st.caption("OKX 模拟盘（x-simulated-trading）。密钥保存在本地 .secrets/okx_paper.json，不上传仓库。")

    trader = st.session_state.get("trader")

    creds = load_okx_credentials()
    if "trade_okx_api_key" not in st.session_state:
        st.session_state["trade_okx_api_key"] = creds.get("api_key") or st.session_state.get("okx_api_key", "")
    if "trade_okx_secret_key" not in st.session_state:
        st.session_state["trade_okx_secret_key"] = creds.get("secret_key") or st.session_state.get("okx_secret_key", "")
    if "trade_okx_passphrase" not in st.session_state:
        st.session_state["trade_okx_passphrase"] = creds.get("passphrase") or st.session_state.get("okx_passphrase", "")

    st.markdown("**API 密钥**")
    api_key = st.text_input("API Key", type="password", key="trade_okx_api_key")
    secret_key = st.text_input("Secret", type="password", key="trade_okx_secret_key")
    passphrase = st.text_input("Passphrase", type="password", key="trade_okx_passphrase")

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("保存到本地", type="primary", use_container_width=True, key="btn_save_okx"):
            path = save_okx_credentials(api_key, secret_key, passphrase)
            if trader is not None:
                trader.update_credentials(api_key, secret_key, passphrase)
            st.success(f"已写入 {path}")
    with c2:
        if st.button("保存并测试连通", use_container_width=True, key="btn_test_okx_trade"):
            save_okx_credentials(api_key, secret_key, passphrase)
            if trader is None:
                st.error("trader 未初始化")
            else:
                trader.update_credentials(api_key, secret_key, passphrase)
                bal = trader.test_connection_and_balance()
                st.session_state["okx_balance"] = bal
                if bal.get("status") == "success":
                    st.success(f"可用 ≈ {bal.get('avail_usdt', 0):,.2f} USDT")
                else:
                    st.warning(bal.get("msg", "失败"))
    with c3:
        if st.button("清除本地密钥", use_container_width=True, key="btn_clear_okx"):
            clear_okx_credentials()
            st.session_state["trade_okx_api_key"] = ""
            st.session_state["trade_okx_secret_key"] = ""
            st.session_state["trade_okx_passphrase"] = ""
            st.session_state["okx_api_key"] = ""
            st.session_state["okx_secret_key"] = ""
            st.session_state["okx_passphrase"] = ""
            st.info("已删除 .secrets/okx_paper.json")

    bal = st.session_state.get("okx_balance")
    if bal and bal.get("status") == "success":
        st.metric("模拟盘可用 USDT", f"{bal.get('avail_usdt', 0):,.2f}")

    st.divider()
    st.markdown("**发单控制**")
    on = st.toggle(
        "自动发单总闸",
        value=st.session_state.get("autonomous_on", False),
        key="trade_auto_toggle",
    )
    st.session_state["autonomous_on"] = on
    if on:
        st.markdown(
            '<span class="status-on">● 已开启 · 主盘明确方向时自动 Maker</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-off">○ 关闭 · 仅手动测试</span>',
            unsafe_allow_html=True,
        )

    side = st.selectbox("测试方向", ["UP", "DOWN"], key="trade_test_side")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("测试发单", use_container_width=True, key="btn_test_order"):
            if trader is None:
                st.error("trader 未初始化")
            else:
                last_close = float(st.session_state.get("last_live_price") or 0) or 65000.0
                res = trader.execute_autonomous_step(
                    pred_dir=side,
                    last_close=last_close,
                    avail_usdt=float((bal or {}).get("avail_usdt") or 10000.0),
                    realized_vol=0.002,
                )
                st.session_state["last_trade_res"] = res
                st.write(res)
    with b2:
        if st.button("刷新订单列表", use_container_width=True, key="btn_refresh_orders"):
            st.session_state["refresh_orders"] = True

    last = st.session_state.get("last_trade_res")
    if last:
        st.caption(f"最近一次发单: {last}")

    st.markdown("**订单审计（DB）**")
    if trader is None:
        st.caption("trader 未初始化")
    else:
        try:
            orders = trader.get_order_audit_logs(limit=30)
            if orders is not None and not orders.empty:
                render_dataframe(orders)
            else:
                st.caption("暂无订单记录")
        except Exception as e:
            st.warning(str(e))

    csv_path = Path("data/processed/paper_trading_history.csv")
    if csv_path.exists():
        st.download_button(
            "下载 paper_trading_history.csv",
            data=csv_path.read_text(encoding="utf-8"),
            file_name="paper_trading_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
