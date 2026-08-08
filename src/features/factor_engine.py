"""因子引擎：登记式因子组，统一产出可进模型的因子列。

因子组：
- technical       量价技术（由 TechnicalIndicators 计算，这里只登记，不重复算）
- microstructure  K 线代理微观结构：收盘位置、上下影线占比、区间/量能 z、短期自相关
- derivatives     衍生品：资金费率 z、持仓量(OI)变化/z、多空持仓比、主动买卖失衡
                  （数据源为库表 derivatives / funding，离线缺失时置 0）
- reconciliation  对账因子：预测偏差的滚动均值/波动/命中率/新鲜度。
                  对账记录本身就是因子——偏差有自相关时，模型能学到纠偏方向。

外部数据缺失的组整体置 0（与 features 其它可选块同策略），特征审计器会剪掉常量列。
asof 合并只取「过去已发生」的事件值，无前视。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import get_config
from src.utils.db import connect as db_connect
from src.utils.time_utils import to_naive_utc

DEFAULT_DB = Path("okx_history/bars.db")

# 因子清单（供 UI/文档展示；键=组，值=(说明, 因子列)）
FACTOR_GROUPS: Dict[str, Dict[str, Any]] = {
    "technical": {
        "title": "量价与技术",
        "note": "由 TechnicalIndicators 提供（波动率/Hurst/EMA/RSI/MACD/布林/ATR/VWAP/微观量价）",
        "columns": [],
    },
    "microstructure": {
        "title": "K线微观结构",
        "note": "收盘位置、影线占比、区间与量能 z 分数、短期收益自相关（订单簿代理）",
        "columns": [
            "close_pos_in_range", "upper_shadow_ratio", "lower_shadow_ratio",
            "range_z", "volume_z", "ret_autocorr_lag1",
        ],
    },
    "derivatives": {
        "title": "衍生品",
        "note": "资金费率 z、OI 变化与 z、多空持仓比、主动买卖失衡（OKX 衍生品快照表 asof 合并）",
        "columns": [
            "deriv_funding_z", "deriv_oi_chg", "deriv_oi_z",
            "deriv_ls_ratio", "deriv_ls_z", "deriv_taker_imb", "deriv_taker_imb_ema",
        ],
    },
    "reconciliation": {
        "title": "对账偏差",
        "note": "预测偏差滚动均值/波动、近期命中率、偏差 z、距上次结算的新鲜度",
        "columns": [
            "recon_bias_mean", "recon_bias_std", "recon_hit_rate",
            "recon_bias_z", "recon_age",
        ],
    },
    "sentiment": {
        "title": "情绪",
        "note": "Fear & Greed 指数(归一)与变化、RSS 新闻情绪及均线、综合分（轻量弱因子）",
        "columns": [
            "sent_fng", "sent_fng_chg", "sent_news", "sent_news_ema", "sent_combined",
        ],
    },
    "mined": {
        "title": "挖掘因子",
        "note": "自动因子挖掘筛出的优质因子（|RankIC_oos| 达标且训练/OOS 同号），"
                "列名 mf_<id>，随因子库动态变化；方向统一为值大=看多下一根",
        "columns": [],   # 动态：由 factor_library 中 status=active 的因子决定
    },
}


class FactorEngine:
    def __init__(self, config=None, db_path: str = str(DEFAULT_DB)):
        self.config = config or get_config()
        self.feat_cfg = self.config.get_section("features") or {}
        self.db_path = Path(db_path)

    # ------------------------------------------------------------------ main
    def build_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        df = self._add_microstructure(df)
        if self.feat_cfg.get("use_derivative_factors", True):
            df = self._merge_derivatives(df)
        if self.feat_cfg.get("use_reconciliation_factors", True):
            df = self._merge_reconciliation(df)
        if self.feat_cfg.get("use_sentiment_factors", True):
            df = self._merge_sentiment(df)
        if self.feat_cfg.get("use_mined_factors", True):
            df = self._merge_mined(df)
        return df

    # -------------------------------------------------------- microstructure
    @staticmethod
    def _add_microstructure(df: pd.DataFrame) -> pd.DataFrame:
        out = df
        rng = (out["high"] - out["low"]).astype(float)
        rng_safe = rng.replace(0.0, np.nan)
        body_hi = out[["open", "close"]].max(axis=1)
        body_lo = out[["open", "close"]].min(axis=1)
        out["close_pos_in_range"] = (((out["close"] - out["low"]) / (rng_safe + 1e-12)) * 2.0 - 1.0).fillna(0.0)
        out["upper_shadow_ratio"] = ((out["high"] - body_hi) / (rng_safe + 1e-12)).fillna(0.0)
        out["lower_shadow_ratio"] = ((body_lo - out["low"]) / (rng_safe + 1e-12)).fillna(0.0)
        rel_range = (rng / (out["close"] + 1e-9))
        mu = rel_range.rolling(96, min_periods=12).mean()
        sd = rel_range.rolling(96, min_periods=12).std()
        out["range_z"] = ((rel_range - mu) / (sd + 1e-12)).fillna(0.0)
        vol = out["volume"].astype(float)
        vmu = vol.rolling(96, min_periods=12).mean()
        vsd = vol.rolling(96, min_periods=12).std()
        out["volume_z"] = ((vol - vmu) / (vsd + 1e-12)).fillna(0.0)
        ret1 = out["close"].pct_change()
        out["ret_autocorr_lag1"] = ret1.rolling(36, min_periods=12).corr(ret1.shift(1)).fillna(0.0)
        return out

    # ----------------------------------------------------------- derivatives
    def _load_derivatives_events(self) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        try:
            with db_connect(self.db_path, timeout=5.0) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "derivatives" not in tables:
                    return pd.DataFrame()
                df = pd.read_sql_query(
                    "SELECT ts, oi, funding, ls_ratio, taker_buy, taker_sell "
                    "FROM derivatives ORDER BY ts ASC", conn)
            if df.empty:
                return df
            df["timestamp"] = to_naive_utc(pd.to_datetime(df["ts"], unit="s", utc=True))
            return df.drop(columns=["ts"])
        except Exception:
            return pd.DataFrame()

    def _merge_derivatives(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = FACTOR_GROUPS["derivatives"]["columns"]
        ev = self._load_derivatives_events()
        if ev.empty:
            for c in cols:
                df[c] = 0.0
            return df

        ev = ev.sort_values("timestamp").reset_index(drop=True)
        ev["timestamp"] = to_naive_utc(ev["timestamp"])  # 统一 ns，避免 merge_asof 分辨率冲突
        oi = pd.to_numeric(ev.get("oi"), errors="coerce")
        ev["deriv_oi_chg"] = oi.pct_change(6)
        oi_mu = oi.rolling(72, min_periods=12).mean()
        oi_sd = oi.rolling(72, min_periods=12).std()
        ev["deriv_oi_z"] = (oi - oi_mu) / (oi_sd + 1e-12)
        ls = pd.to_numeric(ev.get("ls_ratio"), errors="coerce")
        ls_mu = ls.rolling(72, min_periods=12).mean()
        ls_sd = ls.rolling(72, min_periods=12).std()
        ev["deriv_ls_ratio"] = ls
        ev["deriv_ls_z"] = (ls - ls_mu) / (ls_sd + 1e-12)
        tb = pd.to_numeric(ev.get("taker_buy"), errors="coerce")
        ts_ = pd.to_numeric(ev.get("taker_sell"), errors="coerce")
        imb = (tb - ts_) / (tb + ts_ + 1e-12)
        ev["deriv_taker_imb"] = imb
        ev["deriv_taker_imb_ema"] = imb.ewm(span=12, adjust=False).mean()
        keep = ["timestamp", "deriv_oi_chg", "deriv_oi_z", "deriv_ls_ratio", "deriv_ls_z",
                "deriv_taker_imb", "deriv_taker_imb_ema"]
        left = df.sort_values("timestamp").reset_index(drop=True)
        left["timestamp"] = to_naive_utc(left["timestamp"])
        merged = pd.merge_asof(left, ev[keep], on="timestamp", direction="backward")
        for c in ["deriv_oi_chg", "deriv_oi_z", "deriv_ls_ratio", "deriv_ls_z",
                  "deriv_taker_imb", "deriv_taker_imb_ema"]:
            merged[c] = pd.to_numeric(merged[c], errors="coerce")
        merged["deriv_ls_ratio"] = merged["deriv_ls_ratio"].ffill()
        merged[cols[1:]] = merged[cols[1:]].fillna(0.0)
        merged["deriv_ls_ratio"] = merged["deriv_ls_ratio"].fillna(1.0)

        # 资金费率 z：基于 df 上已 asof 合并的 funding_rate 与库内历史的滚动偏离
        if "funding_rate" in merged.columns:
            fr = pd.to_numeric(merged["funding_rate"], errors="coerce").fillna(0.0)
            fr_mu = fr.rolling(90, min_periods=12).mean()
            fr_sd = fr.rolling(90, min_periods=12).std()
            merged["deriv_funding_z"] = ((fr - fr_mu) / (fr_sd + 1e-12)).fillna(0.0)
        else:
            merged["deriv_funding_z"] = 0.0
        return merged

    # --------------------------------------------------------- reconciliation
    def _load_reconciliation_events(self) -> pd.DataFrame:
        """已结算对账事件（专人表 reconciliation，因子源）。"""
        if not self.db_path.exists():
            return pd.DataFrame()
        try:
            with db_connect(self.db_path, timeout=5.0) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "reconciliation" not in tables:
                    return pd.DataFrame()
                df = pd.read_sql_query(
                    "SELECT target_ts, residual, is_correct FROM reconciliation "
                    "WHERE residual IS NOT NULL ORDER BY target_ts ASC", conn)
            if df.empty:
                return df
            df["timestamp"] = to_naive_utc(pd.to_datetime(df["target_ts"], unit="s", utc=True))
            return df.drop(columns=["target_ts"])
        except Exception:
            return pd.DataFrame()

    def _merge_reconciliation(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = FACTOR_GROUPS["reconciliation"]["columns"]
        ev = self._load_reconciliation_events()
        if ev.empty:
            df["recon_bias_mean"] = 0.0
            df["recon_bias_std"] = 0.0
            df["recon_hit_rate"] = 0.5
            df["recon_bias_z"] = 0.0
            df["recon_age"] = 288.0
            return df

        ev = ev.sort_values("timestamp").reset_index(drop=True)
        ev["timestamp"] = to_naive_utc(ev["timestamp"])
        res = pd.to_numeric(ev["residual"], errors="coerce")
        hit = pd.to_numeric(ev["is_correct"], errors="coerce")
        ev["recon_bias_mean"] = res.rolling(12, min_periods=3).mean()
        ev["recon_bias_std"] = res.rolling(12, min_periods=3).std()
        ev["recon_hit_rate"] = hit.rolling(24, min_periods=6).mean()
        rmu = res.rolling(48, min_periods=8).mean()
        rsd = res.rolling(48, min_periods=8).std()
        ev["recon_bias_z"] = (res - rmu) / (rsd + 1e-9)
        keep = ["timestamp", "recon_bias_mean", "recon_bias_std", "recon_hit_rate", "recon_bias_z"]
        left = df.sort_values("timestamp").reset_index(drop=True)
        left["timestamp"] = to_naive_utc(left["timestamp"])
        merged = pd.merge_asof(left, ev[keep], on="timestamp", direction="backward")
        # 距最近一次结算的 bar 数（越陈旧的偏差参考意义越弱，封顶 288）
        last_ev_ts = (
            pd.merge_asof(
                merged[["timestamp"]], ev[["timestamp"]].rename(columns={"timestamp": "ev_ts"}),
                left_on="timestamp", right_on="ev_ts", direction="backward",
            )["ev_ts"]
        )
        age = (merged["timestamp"] - last_ev_ts).dt.total_seconds() / 300.0
        merged["recon_age"] = age.clip(0, 288).fillna(288.0)
        merged["recon_bias_mean"] = merged["recon_bias_mean"].fillna(0.0)
        merged["recon_bias_std"] = merged["recon_bias_std"].fillna(0.0)
        merged["recon_hit_rate"] = merged["recon_hit_rate"].fillna(0.5)
        merged["recon_bias_z"] = merged["recon_bias_z"].fillna(0.0)
        return merged

    # ---------------------------------------------------------------- mined
    def _merge_mined(self, df: pd.DataFrame) -> pd.DataFrame:
        """注入挖掘因子：从 factor_library 读 active 因子，用共享算子计算列。

        与 ohlcv 同源、位置对齐，无需 asof；ic_oos<0 的列取负统一方向。
        库缺失/无激活因子时跳过（不产生列，特征审计不受影响）。
        """
        try:
            from src.features.factor_miner import FactorMiner, compute_op
            acts = FactorMiner(self.config, str(self.db_path)).active_factors()
        except Exception:
            return df
        if not acts:
            return df
        out = df.copy()
        if "timestamp" not in out.columns:
            out["timestamp"] = pd.to_datetime(out["ts"], unit="s")
        base = out.sort_values("timestamp").reset_index(drop=True)
        tmp: Dict[str, Any] = {}
        for a in acts:
            col = f"mf_{a['expr_id'][:8]}"
            try:
                s = compute_op(base, a["op"], a["params"])
            except Exception:
                continue
            if a["ic_oos"] < 0:
                s = -s  # 方向归一：值大 = 看多下一根
            tmp[col] = np.asarray(s.fillna(0.0).values, dtype=float)
        if not tmp:
            return df
        mined_df = pd.DataFrame(tmp, index=base.index)
        mined_df["timestamp"] = base["timestamp"].values
        out = out.merge(mined_df, on="timestamp", how="left")
        for c in tmp:
            out[c] = out[c].fillna(0.0)
        return out

    # ------------------------------------------------------------- sentiment
    def _load_sentiment_events(self) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        try:
            with db_connect(self.db_path, timeout=5.0) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "sentiment" not in tables:
                    return pd.DataFrame()
                df = pd.read_sql_query(
                    "SELECT ts, fng, news_score FROM sentiment "
                    "WHERE symbol='BTC-USDT-SWAP' ORDER BY ts ASC", conn)
            if df.empty:
                return df
            df["timestamp"] = to_naive_utc(pd.to_datetime(df["ts"], unit="s", utc=True))
            return df.drop(columns=["ts"])
        except Exception:
            return pd.DataFrame()

    def _merge_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = FACTOR_GROUPS["sentiment"]["columns"]
        ev = self._load_sentiment_events()
        if ev.empty:
            for c in cols:
                df[c] = 0.0
            return df

        ev = ev.sort_values("timestamp").reset_index(drop=True)
        ev["timestamp"] = to_naive_utc(ev["timestamp"])
        fng = pd.to_numeric(ev["fng"], errors="coerce").ffill()
        news = pd.to_numeric(ev["news_score"], errors="coerce").fillna(0.0)
        ev["sent_fng"] = (fng - 50.0) / 50.0            # -1(极恐惧) ~ +1(极贪婪)
        ev["sent_fng_chg"] = fng.diff(3) / 50.0          # F&G 为日频，chg(3)≈3日变化
        ev["sent_news"] = news
        ev["sent_news_ema"] = news.ewm(span=6, adjust=False).mean()
        ev["sent_combined"] = 0.5 * ev["sent_fng"] + 0.5 * news
        keep = ["timestamp"] + cols
        left = df.sort_values("timestamp").reset_index(drop=True)
        left["timestamp"] = to_naive_utc(left["timestamp"])
        merged = pd.merge_asof(left, ev[keep], on="timestamp", direction="backward")
        for c in cols:
            merged[c] = pd.to_numeric(merged[c], errors="coerce").fillna(0.0)
        return merged

    # -------------------------------------------------------------------- UI
    @staticmethod
    def describe() -> List[Dict[str, Any]]:
        out = []
        for key, g in FACTOR_GROUPS.items():
            out.append({"key": key, "title": g["title"], "note": g["note"], "columns": g["columns"]})
        return out
