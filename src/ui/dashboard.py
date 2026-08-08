"""
BTC 5m 量化终端 · Web UI
无侧边栏：全部能力放在页签内。注意控制 session 体积，避免回测后内存膨胀。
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
from src.ui.pages import _tab_backtest, _tab_data, _tab_live, _tab_settings, _tab_train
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
        "n_future_bars": 6,
        "auto_6min": True,
        "last_results": None,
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

    st.markdown(
        f"""
        <div class="topbar">
            <div class="topbar-title">⚡ BTC-USDT-SWAP · 5m 终端</div>
            <div class="topbar-sub">{db_meta_summary(db_path)} · {datetime.now().strftime('%H:%M:%S')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_train, tab_bt, tab_data, tab_set = st.tabs(
        ["主盘", "训练验证", "回测", "数据系统", "设置"]
    )
    with tab_live:
        _tab_live(
            n_future_bars=int(st.session_state.get("n_future_bars", 6)),
            auto_6min=bool(st.session_state.get("auto_6min", True)),
        )
    with tab_train:
        _tab_train()
    with tab_bt:
        _tab_backtest()
    with tab_data:
        _tab_data()
    with tab_set:
        _tab_settings(db_path)
