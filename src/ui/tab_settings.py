"""UI tab: settings (replaces sidebar)."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.dashboard_helpers import db_meta_summary, force_gc, slim_session_heavy_keys


def _tab_settings(db_path: Path):
    st.markdown('<div class="section-title">系统设置</div>', unsafe_allow_html=True)
    st.caption(db_meta_summary(db_path))

    st.session_state["n_future_bars"] = st.slider(
        "主盘预测 K 线数",
        3,
        18,
        int(st.session_state.get("n_future_bars", 6)),
        3,
        key="set_n_future",
    )
    st.session_state["auto_6min"] = st.toggle(
        "主盘 6 分钟自动同步",
        value=bool(st.session_state.get("auto_6min", True)),
        key="set_auto_6min",
    )

    st.markdown("**OKX 模拟盘密钥**")
    api_key = st.text_input("API Key", type="password", key="okx_api_key")
    secret_key = st.text_input("Secret", type="password", key="okx_secret_key")
    passphrase = st.text_input("Passphrase", type="password", key="okx_passphrase")
    if st.button("更新并测试连通", use_container_width=True, key="btn_test_okx"):
        st.session_state["trader"].update_credentials(api_key, secret_key, passphrase)
        bal = st.session_state["trader"].test_connection_and_balance()
        if bal.get("status") == "success":
            st.success(f"可用 ≈ {bal.get('avail_usdt', 0):,.2f} USDT")
        else:
            st.warning(bal.get("msg", "失败"))

    st.divider()
    st.markdown("**内存**")
    st.caption("回测/训练会占用大量内存。跑完后可点下方释放 session 中的大对象。")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("释放回测/训练缓存", use_container_width=True, key="btn_gc_cache"):
            slim_session_heavy_keys()
            force_gc()
            st.success("已清理 last_results / eval 大对象，并触发 GC")
    with c2:
        if st.button("仅触发 GC", use_container_width=True, key="btn_gc_only"):
            n = force_gc()
            st.info(f"gc.collect() → {n}")
