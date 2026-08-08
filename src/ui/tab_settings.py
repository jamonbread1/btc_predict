"""系统设置页。"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.dashboard_helpers import db_meta_summary, force_gc, slim_session_heavy_keys
from src.utils.secrets_store import clear_okx_credentials, load_okx_credentials, save_okx_credentials


def _tab_settings(db_path: Path | None = None):
    if db_path is None:
        db_path = Path("okx_history/bars.db")
    else:
        db_path = Path(db_path)
    st.markdown('<div class="section-title">系统设置</div>', unsafe_allow_html=True)
    st.caption(db_meta_summary(db_path))

    st.session_state["n_future_bars"] = st.slider(
        "主盘预测 K 线根数（与主盘滑条同步）",
        3,
        18,
        int(st.session_state.get("n_future_bars", 6)),
        3,
        key="settings_n_future_bars",
    )
    st.session_state["auto_6min"] = st.toggle(
        "主盘自动同步行情",
        value=bool(st.session_state.get("auto_6min", True)),
        key="set_auto_6min",
    )
    st.session_state["live_sync_seconds"] = st.slider(
        "自动同步间隔（秒）",
        60,
        360,
        int(st.session_state.get("live_sync_seconds", 90)),
        30,
        key="set_live_sync_seconds",
        help="5 分钟 K 线建议 60～120 秒拉取一次，过短会打满公开接口限频。",
    )

    st.markdown("**OKX 模拟盘密钥（本地保存）**")
    st.caption("写入项目目录 .secrets/okx_paper.json，已 gitignore。")
    creds = load_okx_credentials()
    if "set_okx_api_key" not in st.session_state:
        st.session_state["set_okx_api_key"] = creds.get("api_key") or st.session_state.get("okx_api_key", "")
    if "set_okx_secret_key" not in st.session_state:
        st.session_state["set_okx_secret_key"] = creds.get("secret_key") or st.session_state.get("okx_secret_key", "")
    if "set_okx_passphrase" not in st.session_state:
        st.session_state["set_okx_passphrase"] = creds.get("passphrase") or st.session_state.get("okx_passphrase", "")

    api_key = st.text_input("API Key", type="password", key="set_okx_api_key")
    secret_key = st.text_input("Secret", type="password", key="set_okx_secret_key")
    passphrase = st.text_input("Passphrase", type="password", key="set_okx_passphrase")

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("保存密钥", key="btn_save_okx_set"):
            path = save_okx_credentials(api_key, secret_key, passphrase)
            trader = st.session_state.get("trader")
            if trader is not None:
                trader.update_credentials(api_key, secret_key, passphrase)
            st.success(f"已保存 {path}")
    with c2:
        if st.button("保存并测试", key="btn_test_okx_set"):
            save_okx_credentials(api_key, secret_key, passphrase)
            trader = st.session_state.get("trader")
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
        if st.button("清除本地密钥", key="btn_clear_okx_set"):
            clear_okx_credentials()
            st.info("已清除")

    st.divider()
    st.markdown("**内存**")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("释放回测/训练缓存", key="btn_gc_cache"):
            slim_session_heavy_keys()
            force_gc()
            st.success("已清理（不会在切页时自动清除）")
    with c2:
        if st.button("仅触发 GC", key="btn_gc_only"):
            st.info(f"gc.collect() → {force_gc()}")
