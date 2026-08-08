"""策略回测页：结果写入 session，切页后仍可展示。"""
from __future__ import annotations

import datetime as _dt
import time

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


_METRIC_LABELS = [
    ("total_return_pct", "总回报 %"),
    ("annualized_return_pct", "年化回报 %"),
    ("sharpe_ratio", "夏普比率"),
    ("sortino_ratio", "索提诺比率"),
    ("max_drawdown_pct", "最大回撤 %"),
    ("win_rate_pct", "胜率 %"),
    ("profit_factor", "盈亏因子"),
    ("total_trades", "平仓笔数"),
    ("avg_trade_pnl", "平均每笔盈亏"),
    ("fees_paid", "手续费合计"),
    ("funding_paid", "资金费合计"),
]


def _tab_backtest():
    st.markdown('<div class="section-title">策略回测</div>', unsafe_allow_html=True)
    st.caption(
        "回测结果会保存在本会话中，切换分页后再回来仍可查看。"
        "默认关闭 Optuna；权益曲线已降采样，避免页面卡死。"
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        model_choice = st.selectbox(
            "模型",
            ["lightgbm", "ensemble", "xgboost", "catboost", "random_forest"],
            key="bt_model",
        )
    with c2:
        max_bars = st.number_input(
            "最近 N 根 K 线（0=全量，大样本很慢）",
            min_value=0,
            max_value=500_000,
            value=30_000,
            step=5_000,
            key="bt_max_bars",
            help="建议先 3～5 万根验证；全量 30 万根耗时长且容易过拟合噪声。",
        )
    with c3:
        use_synth = st.toggle("使用合成数据", value=False, key="bt_synth")
        compound = st.toggle("复利仓位", value=False, key="bt_compound")

    conf_thr = st.slider(
        "信号最低置信度（低于则视为震荡不开仓）",
        0.40,
        0.75,
        float(st.session_state.get("bt_min_conf", 0.55)),
        0.01,
        key="bt_min_conf",
    )

    run_clicked = st.button("开始训练 + 扣费回测", type="primary", key="btn_full_bt")
    if run_clicked:
        runner = None
        res = None
        try:
            file_path = None
            if use_synth:
                from src.data.sample_generator import generate_synthetic_btc_data

                file_path = "data/raw/BTC-USDT-SWAP_5m.csv"
                n = int(max_bars) if max_bars and max_bars > 0 else 6000
                generate_synthetic_btc_data(timeframe="5m", n_periods=n, output_path=file_path)

            with st.spinner("训练与回测进行中，请稍候…"):
                cfg = get_config()
                cfg.update("training", "tune_hyperparams", False)
                cfg.update("backtest", "compound", bool(compound))
                cfg.update("backtest", "min_confidence", float(conf_thr))
                runner = PipelineRunner(cfg)
                if max_bars and int(max_bars) > 0 and not use_synth:
                    res = _run_with_max_bars(runner, model_choice, int(max_bars))
                else:
                    res = runner.run_all(file_path=file_path, model_type=model_choice)

                slim = slim_backtest_payload(res)
                st.session_state["last_results"] = slim
                st.session_state["last_results_ts"] = time.time()
            m = (slim.get("backtest") or {}).get("metrics") or {}
            st.success(
                f"回测完成 · 终值 {slim['backtest'].get('final_capital')} · "
                f"总回报 {m.get('total_return_pct', '—')}% · "
                f"手续费 {m.get('fees_paid', '—')}"
            )
        except Exception as e:
            st.exception(e)
        finally:
            if runner is not None:
                runner.dataset_splits = {}
                runner.model = None
                runner.backtest_results = {}
            try:
                del res, runner
            except Exception:
                pass
            force_gc()

    res = st.session_state.get("last_results")
    if not res or not res.get("backtest"):
        st.info("尚未有回测结果。请在上方点击「开始训练 + 扣费回测」。")
        return

    bt = res["backtest"]
    metrics = bt.get("metrics") or {}
    equity_df = bt.get("equity_df")
    trades_df = bt.get("trades_df")

    st.markdown("#### 回测成绩单")
    if st.session_state.get("last_results_ts"):
        ts = float(st.session_state["last_results_ts"])
        st.caption(f"结果缓存时间：{_dt.datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S')}")

    cols = st.columns(4)
    for i, (k, label) in enumerate(_METRIC_LABELS):
        val = metrics.get(k, "—")
        if isinstance(val, float):
            text = f"{val:.4g}" if abs(val) < 1000 else f"{val:,.2f}"
        else:
            text = str(val)
        cols[i % 4].metric(label, text)

    st.metric("期末资金", f"{bt.get('final_capital', '—')}")
    if metrics.get("note"):
        st.caption(str(metrics["note"]))
    if metrics.get("data_qc"):
        st.caption(f"数据质检：{metrics['data_qc']}")

    with st.expander("完整指标（与命令行成绩单一致）", expanded=False):
        lines = [f"• {k}: {v}" for k, v in metrics.items()]
        st.code("\n".join(lines) if lines else "无指标", language="text")

    if equity_df is not None and not getattr(equity_df, "empty", True):
        st.markdown("#### 权益曲线")
        fig_eq = plot_equity_curve(equity_df, trades_df, title="策略权益曲线（已降采样）")
        render_plotly(fig_eq)

    imp = res.get("feature_importance")
    if imp is not None and not getattr(imp, "empty", True):
        st.markdown("#### 特征重要度")
        try:
            fig_imp = plot_feature_importance(imp, top_n=12)
            render_plotly(fig_imp)
        except Exception:
            render_dataframe(imp)

    if trades_df is not None and not getattr(trades_df, "empty", True):
        st.markdown("#### 最近成交（最多展示 50 笔）")
        render_dataframe(trades_df.tail(50))

    if st.button("清除本页回测缓存", key="btn_clear_bt_cache"):
        st.session_state["last_results"] = None
        st.session_state["last_results_ts"] = None
        force_gc()
        st.rerun()


def _run_with_max_bars(runner: PipelineRunner, model_type: str, max_bars: int):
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
    return {"splits": None, "model": runner.model, "backtest": bt}
