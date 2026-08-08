"""Paper trading tab: keys, balance, manual/auto orders, audit."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.dashboard_helpers import render_dataframe
from src.utils.secrets_store import clear_okx_credentials, load_okx_credentials, save_okx_credentials


def _tab_trade():
    st.markdown('<div class="section-title">\u6a21\u62df\u76d8\u4e0b\u5355</div>', unsafe_allow_html=True)
    st.caption("OKX simulated trading. Keys in .secrets/okx_paper.json")

    trader = st.session_state.get("trader")

    creds = load_okx_credentials()
    if "trade_okx_api_key" not in st.session_state:
        st.session_state["trade_okx_api_key"] = creds.get("api_key") or st.session_state.get("okx_api_key", "")
    if "trade_okx_secret_key" not in st.session_state:
        st.session_state["trade_okx_secret_key"] = creds.get("secret_key") or st.session_state.get("okx_secret_key", "")
    if "trade_okx_passphrase" not in st.session_state:
        st.session_state["trade_okx_passphrase"] = creds.get("passphrase") or st.session_state.get("okx_passphrase", "")

    st.markdown("**API**")
    api_key = st.text_input("API Key", type="password", key="trade_okx_api_key")
    secret_key = st.text_input("Secret", type="password", key="trade_okx_secret_key")
    passphrase = st.text_input("Passphrase", type="password", key="trade_okx_passphrase")

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Save", type="primary", key="btn_save_okx"):
            path = save_okx_credentials(api_key, secret_key, passphrase)
            if trader is not None:
                trader.update_credentials(api_key, secret_key, passphrase)
            st.success(f"saved {path}")
    with c2:
        if st.button("Save & test", key="btn_test_okx_trade"):
            save_okx_credentials(api_key, secret_key, passphrase)
            if trader is None:
                st.error("trader not ready")
            else:
                trader.update_credentials(api_key, secret_key, passphrase)
                bal = trader.test_connection_and_balance()
                st.session_state["okx_balance"] = bal
                if bal.get("status") == "success":
                    st.success(f"avail ~ {bal.get('avail_usdt', 0):,.2f} USDT")
                else:
                    st.warning(bal.get("msg", "fail"))
    with c3:
        if st.button("Clear keys", key="btn_clear_okx"):
            clear_okx_credentials()
            for k in ("trade_okx_api_key", "trade_okx_secret_key", "trade_okx_passphrase",
                      "okx_api_key", "okx_secret_key", "okx_passphrase"):
                st.session_state[k] = ""
            st.info("cleared")

    bal = st.session_state.get("okx_balance")
    if bal and bal.get("status") == "success":
        st.metric("USDT", f"{bal.get('avail_usdt', 0):,.2f}")

    st.divider()
    on = st.toggle("Auto trade", value=st.session_state.get("autonomous_on", False), key="trade_auto_toggle")
    st.session_state["autonomous_on"] = on

    side = st.selectbox("Test side", ["UP", "DOWN"], key="trade_test_side")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("Test order", key="btn_test_order"):
            if trader is None:
                st.error("trader not ready")
            else:
                last_close = float(st.session_state.get("last_live_price") or 0) or 65000.0
                res = trader.execute_autonomous_step(
                    pred_dir=side,
                    last_close=last_close,
                    avail_usdt=float((bal or {}).get("avail_usdt") or 10000.0),
                    realized_vol=0.002,
                    confidence=60.0,
                    expected_move=0.0012,
                    skip_cost_check=True,
                )
                st.session_state["last_trade_res"] = res
                st.write(res)
    with b2:
        if st.button("Refresh orders", key="btn_refresh_orders"):
            st.session_state["refresh_orders"] = True

    last = st.session_state.get("last_trade_res")
    if last:
        st.caption(f"last: {last}")

    st.markdown("**Orders**")
    if trader is None:
        st.caption("trader not ready")
    else:
        try:
            orders = trader.get_order_audit_logs(limit=30)
            if orders is not None and not orders.empty:
                render_dataframe(orders)
            else:
                st.caption("no orders")
        except Exception as e:
            st.warning(str(e))

    csv_path = Path("data/processed/paper_trading_history.csv")
    if csv_path.exists():
        st.download_button(
            "Download CSV",
            data=csv_path.read_text(encoding="utf-8"),
            file_name="paper_trading_history.csv",
            mime="text/csv",
        )
