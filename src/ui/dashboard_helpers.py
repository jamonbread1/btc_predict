"""Shared UI helpers."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st


def render_plotly(fig):
    try:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})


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
