"""主仪表盘：页签布局，无侧边栏。"""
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
from src.ui.pages import _tab_backtest, _tab_data, _tab_live, _tab_settings, _tab_trade, _tab_train
from src.ui.styles import inject_custom_css
from src.utils.secrets_store import load_okx_credentials


def _init_state():
    def _safe(name, factory, fallback=None):
        try:
            return factory()
        except Exception as e:
            import traceback

            traceback.print_exc()
            st.warning(f"{name} 初始化失败（已降级）: {e}")
            return fallback

    defaults = {
        "fetcher": lambda: _safe("LiveCandleFetcher", LiveCandleFetcher),
        "future_predictor": lambda: _safe("FutureTrendPredictor", FutureTrendPredictor),
        "tuner": lambda: _safe("OnlineSelfTuner", lambda: OnlineSelfTuner(db_path="okx_history/bars.db")),
        "oracle": lambda: _safe(
            "ChainlinkOracle", lambda: ChainlinkOracleFetcher(symbol="BTC/USD", db_path="okx_history/bars.db")
        ),
        "trader": lambda: _safe("OKXPaperTrader", lambda: OKXPaperTrader(db_path="okx_history/bars.db")),
        "autonomous_on": False,
        "last_auto_trade_ts": 0,
        "last_6min_run_ts": 0,
        "eval_report": None,
        "smoke_results": None,
        "history_job_msg": None,
        "n_future_bars": 6,
        "auto_6min": True,
        "last_results": None,
        "last_live_price": 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v() if callable(v) else v

    if not st.session_state.get("_creds_loaded"):
        creds = load_okx_credentials()
        if any(creds.values()):
            st.session_state["okx_api_key"] = creds.get("api_key", "")
            st.session_state["okx_secret_key"] = creds.get("secret_key", "")
            st.session_state["okx_passphrase"] = creds.get("passphrase", "")
            try:
                if st.session_state.get("trader") is not None:
                    st.session_state["trader"].update_credentials(
                        creds.get("api_key", ""),
                        creds.get("secret_key", ""),
                        creds.get("passphrase", ""),
                    )
            except Exception:
                pass
        st.session_state["_creds_loaded"] = True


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

    tabs = st.tabs(["主盘实况", "数据系统", "训练评估", "策略回测", "模拟盘下单", "系统设置"])
    with tabs[0]:
        _tab_live(
            int(st.session_state.get("n_future_bars", 6)),
            bool(st.session_state.get("auto_6min", True)),
        )
    with tabs[1]:
        _tab_data(db_path)
    with tabs[2]:
        _tab_train()
    with tabs[3]:
        _tab_backtest()
    with tabs[4]:
        _tab_trade()
    with tabs[5]:
        _tab_settings(db_path)
