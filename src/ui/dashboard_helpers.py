"""Shared UI helpers · 控制 session 体积，避免网页内存爆炸。"""
from __future__ import annotations

import gc
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st


def render_plotly(fig):
    # scrollZoom=滚轮缩放；displayModeBar=显示工具栏（框选放大/平移/复位）
    cfg = {
        "displayModeBar": True,
        "scrollZoom": True,
        "responsive": True,
        "displaylogo": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    }
    try:
        st.plotly_chart(fig, width="stretch", config=cfg)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=cfg)


def render_dataframe(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True)


def db_meta_summary(db_path: Path) -> str:
    if not db_path.exists():
        return "未检测到 bars.db"
    try:
        with sqlite3.connect(db_path, timeout=5.0) as conn:
            df = pd.read_sql_query(
                "SELECT n_bars, ts_min, ts_max FROM meta WHERE symbol='BTC-USDT-SWAP' AND bar='5m'",
                conn,
            )
        if df.empty:
            return "bars.db 存在 · meta 空"
        cnt = int(df["n_bars"].iloc[0])
        a = pd.to_datetime(df["ts_min"].iloc[0], unit="s").strftime("%Y-%m-%d")
        b = pd.to_datetime(df["ts_max"].iloc[0], unit="s").strftime("%Y-%m-%d")
        return f"{cnt:,} 根 · {a} → {b}"
    except Exception as e:
        return f"读取失败: {e}"


def downsample_df(df: Optional[pd.DataFrame], max_rows: int = 2000) -> Optional[pd.DataFrame]:
    if df is None or getattr(df, "empty", True):
        return df
    if len(df) <= max_rows:
        return df.reset_index(drop=True)
    step = max(1, len(df) // max_rows)
    return df.iloc[::step].copy().reset_index(drop=True)


def slim_backtest_payload(res: Dict[str, Any]) -> Dict[str, Any]:
    """只把展示需要的轻量结果放进 session_state。"""
    bt = (res or {}).get("backtest") or {}
    equity = bt.get("equity_df")
    trades = bt.get("trades_df")
    if isinstance(equity, pd.DataFrame) and not equity.empty:
        keep = [c for c in ("timestamp", "equity", "close", "signal") if c in equity.columns]
        equity = downsample_df(equity[keep], 2000)
    if isinstance(trades, pd.DataFrame) and not trades.empty:
        trades = trades.tail(300).copy().reset_index(drop=True)

    imp = None
    model = (res or {}).get("model")
    if model is not None:
        try:
            df_imp = model.get_feature_importance()
            if df_imp is not None and not getattr(df_imp, "empty", True):
                imp = df_imp.head(20).copy()
        except Exception:
            imp = None

    return {
        "backtest": {
            "metrics": bt.get("metrics") or {},
            "equity_df": equity,
            "trades_df": trades,
            "initial_capital": bt.get("initial_capital"),
            "final_capital": bt.get("final_capital"),
        },
        "feature_importance": imp,
        "model": None,
        "splits": None,
    }


def slim_eval_report(report: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not report:
        return report
    out = dict(report)
    for k in list(out.keys()):
        v = out[k]
        if isinstance(v, pd.DataFrame) and len(v) > 500:
            out[k] = v.tail(200).copy()
    return out


def slim_session_heavy_keys() -> None:
    for k in ("last_results", "eval_report", "runner_cache"):
        if k in st.session_state:
            st.session_state[k] = None


def force_gc() -> int:
    return gc.collect()
