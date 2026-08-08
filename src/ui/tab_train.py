"""UI tab: train / evaluate."""
from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import get_config


def _tab_train():
    st.markdown('<div class="section-title">本地训练 · 超参调优 · 准确率</div>', unsafe_allow_html=True)
    st.caption("时间切分 train/val/test，可选 Optuna 调 LightGBM / XGBoost / CatBoost，输出准确率与混淆矩阵。")

    c1, c2 = st.columns(2)
    with c1:
        model_type = st.selectbox(
            "模型",
            ["lightgbm", "xgboost", "catboost", "ensemble"],
            index=0,
            key="eval_model",
        )
        max_bars = st.number_input(
            "使用最近 N 根（0=全部）",
            min_value=0,
            max_value=500_000,
            value=8000,
            step=1000,
            key="eval_max_bars",
        )
    with c2:
        trials = st.slider("每个子模型 Optuna trials", 1, 30, 8, key="eval_trials")
        do_tune = st.toggle("开启超参搜索", value=True, key="eval_tune")

    data_src = st.radio(
        "数据来源",
        ["自动（DB / 配置）", "合成样本（快速试跑）"],
        horizontal=True,
        key="eval_src",
    )

    if st.button("开始训练并验证", type="primary", use_container_width=True, key="run_eval"):
        try:
            from src.pipeline.evaluator import TrainValidateEvaluator

            file_path = None
            if data_src.startswith("合成"):
                from src.data.sample_generator import generate_synthetic_btc_data
                out = "data/raw/BTC-USDT-SWAP_5m.csv"
                n = int(max_bars) if max_bars and max_bars > 0 else 6000
                generate_synthetic_btc_data(timeframe="5m", n_periods=n, output_path=out)
                file_path = out

            with st.spinner("训练中，请稍候…"):
                ev = TrainValidateEvaluator(get_config())
                report = ev.run(
                    file_path=file_path,
                    model_type=model_type,
                    max_bars=int(max_bars) if max_bars and max_bars > 0 else None,
                    tune=do_tune,
                    n_trials=int(trials),
                )
            from src.ui.dashboard_helpers import force_gc, slim_eval_report
            st.session_state["eval_report"] = slim_eval_report(report)
            st.session_state["last_results"] = {
                "model": None,
                "splits": None,
                "backtest": None,
            }
            ev.splits = None
            ev.model = None
            force_gc()
            st.success("完成（结果已瘦身，大对象已释放）")
        except Exception as e:
            st.exception(e)

    report = st.session_state.get("eval_report")
    if not report:
        st.info("点击上方按钮开始。手机端建议先用「合成样本」+ trials≤8。")
        return

    st.markdown(
        f'<span class="chip">{escape(str(report.get("model_type")))}</span>'
        f'<span class="chip">tune={report.get("tune")}</span>'
        f'<span class="chip">bars={report.get("n_bars")}</span>',
        unsafe_allow_html=True,
    )

    mcols = st.columns(3)
    for i, split in enumerate(("train", "val", "test")):
        m = report.get(f"metrics_{split}", {})
        with mcols[i]:
            st.metric(
                split.upper(),
                f"{(m.get('accuracy') or 0)*100:.1f}%",
                f"dir_hit={m.get('directional_hit_rate')}",
            )

    te = report.get("metrics_test", {})
    if te:
        st.markdown("**测试集明细**")
        st.write(
            {
                "accuracy": te.get("accuracy"),
                "f1_macro": te.get("f1_macro"),
                "directional_hit_rate": te.get("directional_hit_rate"),
                "log_loss": te.get("log_loss"),
                "pred_distribution": te.get("pred_distribution"),
                "true_distribution": te.get("true_distribution"),
            }
        )
        if te.get("confusion_matrix"):
            st.caption("混淆矩阵 · 行=真实 DOWN/NEU/UP · 列=预测")
            st.dataframe(
                pd.DataFrame(te["confusion_matrix"], index=["DOWN", "NEU", "UP"], columns=["DOWN", "NEU", "UP"]),
                use_container_width=True,
            )

    if report.get("tuned_params"):
        with st.expander("调优后的超参数"):
            st.json(report["tuned_params"])

    detail = Path("data/processed/test_prediction_detail.csv")
    if detail.exists():
        with open(detail, "r", encoding="utf-8") as f:
            st.download_button(
                "下载测试集预测明细 CSV",
                data=f.read(),
                file_name="test_prediction_detail.csv",
                mime="text/csv",
                use_container_width=True,
            )

    st.info("扣费回测请到「回测」页单独运行（避免在 session 中保留大模型）。")
