"""UI tab: backtest."""
from __future__ import annotations

import streamlit as st

from src.config import get_config
from src.pipeline.runner import PipelineRunner
from src.utils.plots import plot_equity_curve, plot_feature_importance
from src.ui.dashboard_helpers import render_dataframe, render_plotly


def _tab_backtest():
    st.markdown('<div class="section-title">回测成绩</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        model_choice = st.selectbox(
            "模型",
            ["ensemble", "lightgbm", "xgboost", "catboost", "random_forest"],
            key="bt_model",
        )
    with c2:
        use_synth = st.toggle("用合成数据（无 DB 时）", value=False, key="bt_synth")

    if st.button("训练 + 扣费回测", type="primary", use_container_width=True, key="btn_full_bt"):
        try:
            file_path = None
            if use_synth:
                from src.data.sample_generator import generate_synthetic_btc_data
                file_path = "data/raw/BTC-USDT-SWAP_5m.csv"
                generate_synthetic_btc_data(timeframe="5m", n_periods=6000, output_path=file_path)
            with st.spinner("训练与回测中…"):
                cfg = get_config()
                cfg.update("training", "tune_hyperparams", False)
                runner = PipelineRunner(cfg)
                res = runner.run_all(file_path=file_path, model_type=model_choice)
                st.session_state["last_results"] = res
            st.success("完成")
        except Exception as e:
            st.exception(e)

    res = st.session_state.get("last_results")
    if not res or not res.get("backtest"):
        st.info("先在本页或「训练」页跑出结果。")
        return

    bt = res["backtest"]
    metrics = bt["metrics"]
    equity_df = bt["equity_df"]
    trades_df = bt["trades_df"]
    model_obj = res.get("model")

    keys = [
        ("total_return_pct", "回报%"),
        ("sharpe_ratio", "夏普"),
        ("max_drawdown_pct", "回撤%"),
        ("win_rate_pct", "胜率%"),
        ("total_trades", "笔数"),
        ("profit_factor", "盈亏比"),
    ]
    cols = st.columns(3)
    for i, (k, label) in enumerate(keys):
        cols[i % 3].metric(label, metrics.get(k, "—"))

    fig_eq = plot_equity_curve(equity_df, trades_df, title="权益曲线")
    render_plotly(fig_eq)

    if model_obj is not None:
        try:
            df_imp = model_obj.get_feature_importance()
            if df_imp is not None and not df_imp.empty:
                fig_imp = plot_feature_importance(df_imp, top_n=12)
                render_plotly(fig_imp)
        except Exception:
            pass

    if trades_df is not None and not trades_df.empty:
        st.markdown("**最近成交**")
        render_dataframe(trades_df.tail(20))
