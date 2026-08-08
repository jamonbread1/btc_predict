"""UI tab: backtest · 结果瘦身后才写入 session，避免 1GB+ 内存。"""
from __future__ import annotations

import streamlit as st

from src.config import get_config
from src.pipeline.runner import PipelineRunner
from src.ui.dashboard_helpers import (
    force_gc,
    render_dataframe,
    render_plotly,
    slim_backtest_payload,
)
from src.utils.plots import plot_equity_curve, plot_feature_importance


def _tab_backtest():
    st.markdown('<div class="section-title">回测成绩</div>', unsafe_allow_html=True)
    st.caption("默认关闭 Optuna；结果只保留指标 + 降采样权益曲线，避免页面卡死。")

    c1, c2, c3 = st.columns(3)
    with c1:
        model_choice = st.selectbox(
            "模型",
            ["lightgbm", "ensemble", "xgboost", "catboost", "random_forest"],
            key="bt_model",
        )
    with c2:
        max_bars = st.number_input(
            "最近 N 根（0=全量，慎用）",
            min_value=0,
            max_value=500_000,
            value=30_000,
            step=5_000,
            key="bt_max_bars",
        )
    with c3:
        use_synth = st.toggle("合成数据", value=False, key="bt_synth")
        compound = st.toggle("复利仓位", value=True, key="bt_compound")

    if st.button("训练 + 扣费回测", type="primary", use_container_width=True, key="btn_full_bt"):
        runner = None
        res = None
        try:
            file_path = None
            if use_synth:
                from src.data.sample_generator import generate_synthetic_btc_data

                file_path = "data/raw/BTC-USDT-SWAP_5m.csv"
                n = int(max_bars) if max_bars and max_bars > 0 else 6000
                generate_synthetic_btc_data(timeframe="5m", n_periods=n, output_path=file_path)

            with st.spinner("训练与回测中… 完成后会自动瘦身结果"):
                cfg = get_config()
                cfg.update("training", "tune_hyperparams", False)
                cfg.update("backtest", "compound", bool(compound))
                runner = PipelineRunner(cfg)
                if max_bars and int(max_bars) > 0 and not use_synth:
                    res = _run_with_max_bars(runner, model_choice, int(max_bars))
                else:
                    res = runner.run_all(file_path=file_path, model_type=model_choice)

                slim = slim_backtest_payload(res)
                st.session_state["last_results"] = slim
            st.success(
                f"完成 · 终值 {slim['backtest'].get('final_capital')} · "
                f"手续费 {slim['backtest'].get('metrics', {}).get('fees_paid', '—')}"
            )
        except Exception as e:
            st.exception(e)
        finally:
            if runner is not None:
                runner.dataset_splits = {}
                runner.model = None
                runner.backtest_results = {}
            del res, runner
            force_gc()

    res = st.session_state.get("last_results")
    if not res or not res.get("backtest"):
        st.info("先在本页跑一次回测。若页面已卡顿，请到「设置」释放缓存。")
        return

    bt = res["backtest"]
    metrics = bt.get("metrics") or {}
    equity_df = bt.get("equity_df")
    trades_df = bt.get("trades_df")

    keys = [
        ("total_return_pct", "回报%"),
        ("annualized_return_pct", "年化%"),
        ("sharpe_ratio", "夏普"),
        ("max_drawdown_pct", "回撤%"),
        ("win_rate_pct", "胜率%"),
        ("total_trades", "平仓笔数"),
        ("profit_factor", "盈亏比"),
        ("fees_paid", "手续费"),
        ("funding_paid", "资金费"),
    ]
    cols = st.columns(3)
    for i, (k, label) in enumerate(keys):
        cols[i % 3].metric(label, metrics.get(k, "—"))

    if metrics.get("note"):
        st.caption(str(metrics["note"]))

    if equity_df is not None and not getattr(equity_df, "empty", True):
        fig_eq = plot_equity_curve(equity_df, trades_df, title="权益曲线（已降采样）")
        render_plotly(fig_eq)

    imp = res.get("feature_importance")
    if imp is not None and not getattr(imp, "empty", True):
        try:
            fig_imp = plot_feature_importance(imp, top_n=12)
            render_plotly(fig_imp)
        except Exception:
            render_dataframe(imp)

    if trades_df is not None and not getattr(trades_df, "empty", True):
        st.markdown("**最近成交（最多 300 笔）**")
        render_dataframe(trades_df.tail(50))


def _run_with_max_bars(runner: PipelineRunner, model_type: str, max_bars: int):
    """只加载最近 max_bars 根，降低内存。"""
    from src.data.loader import DataLoader
    from src.features.pipeline import FeaturePipeline

    loader = DataLoader(runner.config)
    df = loader.load_main_timeframe()
    if df is not None and len(df) > max_bars:
        df = df.iloc[-max_bars:].reset_index(drop=True)
    pipe = FeaturePipeline(runner.config)
    feats = pipe.build_dataset(df)
    del df
    runner.dataset_splits = pipe.split_and_scale(feats)
    del feats
    runner.feature_pipeline = pipe
    runner.train_model(model_type)
    bt = runner.evaluate_and_backtest()
    runner.dataset_splits = {}
    return {
        "splits": None,
        "model": runner.model,
        "backtest": bt,
    }
