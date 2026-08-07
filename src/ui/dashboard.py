"""
BTC 5m 量化终端 · Web UI（桌面 + 手机自适应）
所有原 CLI 能力均可在页面完成，无需命令行。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from src.data.chainlink_fetcher import ChainlinkOracleFetcher
from src.data.live_fetcher import LiveCandleFetcher
from src.pipeline.future_predictor import FutureTrendPredictor
from src.pipeline.online_tuner import OnlineSelfTuner
from src.trading.okx_trader import OKXPaperTrader
from src.ui.dashboard_helpers import db_meta_summary
from src.ui.pages import _tab_backtest, _tab_data, _tab_live, _tab_train
from src.ui.styles import inject_custom_css


def _init_state():
    defaults = {
        "fetcher": lambda: LiveCandleFetcher(),
        "future_predictor": lambda: FutureTrendPredictor(),
        "tuner": lambda: OnlineSelfTuner(db_path="okx_history/bars.db"),
        "oracle": lambda: ChainlinkOracleFetcher(symbol="BTC/USD", db_path="okx_history/bars.db"),
        "trader": lambda: OKXPaperTrader(db_path="okx_history/bars.db"),
        "autonomous_on": False,
        "last_auto_trade_ts": 0,
        "last_6min_run_ts": 0,
        "eval_report": None,
        "smoke_results": None,
        "history_job_msg": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v() if callable(v) else v


def render_dashboard():
    st.set_page_config(
        page_title="BTC 5m 量化终端",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()
    _init_state()
    db_path = Path("okx_history/bars.db")

    with st.sidebar:
        st.markdown("### 设置")
        st.caption("手机点左上角 ▶ 打开设置")
        n_future_bars = st.slider("预测 K 线数", 3, 18, 6, 3)
        st.divider()
        st.markdown("**OKX 模拟盘密钥**")
        api_key = st.text_input("API Key", type="password", key="okx_api_key")
        secret_key = st.text_input("Secret", type="password", key="okx_secret_key")
        passphrase = st.text_input("Passphrase", type="password", key="okx_passphrase")
        if st.button("更新并测试连通", use_container_width=True):
            st.session_state["trader"].update_credentials(api_key, secret_key, passphrase)
            bal = st.session_state["trader"].test_connection_and_balance()
            if bal.get("status") == "success":
                st.success(f"可用 ≈ {bal.get('avail_usdt', 0):,.2f} USDT")
            else:
                st.warning(bal.get("msg", "失败"))
        st.divider()
        st.caption(db_meta_summary(db_path))
        auto_6min = st.toggle("6 分钟自动同步", value=True)
        auto_reload = st.toggle("页面定时刷新", value=False)
        if auto_reload:
            st.markdown('<meta http-equiv="refresh" content="360">', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="topbar">
            <div class="topbar-title">⚡ BTC-USDT-SWAP · 5m 终端</div>
            <div class="topbar-sub">{db_meta_summary(db_path)} · {datetime.now().strftime('%H:%M:%S')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_train, tab_data, tab_bt = st.tabs(["主盘", "训练验证", "数据系统", "回测"])
    with tab_live:
        _tab_live(n_future_bars, auto_6min)
    with tab_train:
        _tab_train()
    with tab_data:
        _tab_data()
    with tab_bt:
        _tab_backtest()


if __name__ == "__main__":
    render_dashboard()
