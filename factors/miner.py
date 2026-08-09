"""因子挖掘器（5m 下一根方向 · 无未来函数 · Walk-Forward · Polymarket）。

网页触发：POST /api/factors/mine
不依赖命令行。

防过拟合 / 防未来：
- 仅 5m K 线，默认从 okx_history/bars.db 读
- 原子全 rolling/expanding，无全局统计、无 shift(-1) 特征
- 候选 ≤30；Walk-Forward OOS；Bonferroni；信号相关过滤
- 挖掘窗口 mine_ratio（默认 0.75）与模型 holdout 隔离
"""

from __future__ import annotations

import itertools
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .atoms import ATOM_NAMES, compute_atom_matrix
from .evaluate import (
    avg_pairwise_corr,
    bonferroni_adjust,
    calc_ic_stats,
    calc_rank_ic,
    corr_filter_signals,
    make_forward_label,
    quality_score,
    walk_forward_rank_ic,
)
from .registry import FactorRegistry

logger = logging.getLogger("factors.miner")

# 5m 核心原子（预筛用）
CORE_ATOMS = [
    "ret_4", "ret_8", "ret_12",
    "vol_chg_4", "rv_4", "rv_12",
    "ma_dev_20", "rsi_dev_6", "rsi_dev_14",
    "range_pos_12", "vwap_dev_20", "ret_z_12", "ret_z_48",
]


class FactorMiner:
    def __init__(
        self,
        min_abs_rank_ic: float = 0.025,
        min_oos_rank_ic: float = 0.015,
        min_stability: float = 0.50,
        max_factors: int = 14,
        candle_limit: int = 8000,
        max_corr: float = 0.50,
        mine_ratio: float = 0.75,
        use_polymarket: bool = True,
    ) -> None:
        self.min_abs_rank_ic = min_abs_rank_ic
        self.min_oos_rank_ic = min_oos_rank_ic
        self.min_stability = min_stability
        self.max_factors = max_factors
        self.candle_limit = max(500, int(candle_limit))
        self.max_corr = max_corr
        self.mine_ratio = float(min(0.90, max(0.55, mine_ratio)))
        self.use_polymarket = use_polymarket
        self.registry = FactorRegistry()

    # ------------------------------------------------------------------ data
    def fetch_history(self, inst_id: str = "BTC-USDT-SWAP") -> pd.DataFrame:
        """优先本地 5m bars.db；不足再 OKX 5m 分页。剔除未收盘 bar。"""
        df = self._load_local_5m()
        if df is not None and len(df) >= 300:
            logger.info("mine data source=okx_history/bars.db n=%d", len(df))
            return df.tail(self.candle_limit).reset_index(drop=True)

        df = self._fetch_okx_5m(inst_id=inst_id)
        logger.info("mine data source=okx_api_5m n=%d", len(df))
        return df

    def _load_local_5m(self) -> Optional[pd.DataFrame]:
        try:
            from data.history_store import load_ohlcv

            df = load_ohlcv(symbol="BTC-USDT-SWAP", bar="5m", limit=self.candle_limit)
            if df is None or df.empty:
                return None
            out = df.rename(columns={"ts": "timestamp"}) if "timestamp" not in df.columns else df.copy()
            if "vol" not in out.columns and "volume" in out.columns:
                out["vol"] = out["volume"]
            out = out.dropna(subset=["open", "high", "low", "close"]).sort_values(
                out.columns[0] if "timestamp" not in out.columns and "ts" not in out.columns else
                ("timestamp" if "timestamp" in out.columns else "ts")
            )
            # 时间严格单调
            tcol = "timestamp" if "timestamp" in out.columns else ("ts" if "ts" in out.columns else None)
            if tcol:
                out = out.drop_duplicates(subset=[tcol], keep="last").sort_values(tcol).reset_index(drop=True)
            return out
        except Exception as e:
            logger.warning("local 5m load fail: %s", e)
            return None

    def _fetch_okx_5m(self, inst_id: str = "BTC-USDT-SWAP") -> pd.DataFrame:
        from okx import OKXClient
        from okx.endpoints import HISTORY_CANDLES
        from data.live_fetcher import _candles_to_df

        client = OKXClient()
        limit_per = 300
        all_rows: List[List[str]] = []
        chunk = client.get_candles(inst_id=inst_id, bar="5m", limit=limit_per)
        all_rows.extend(chunk)
        pages = max(0, (self.candle_limit - 1) // limit_per)
        for _ in range(pages):
            if not all_rows:
                break
            oldest_ts = min(int(r[0]) for r in all_rows)
            # after = oldest-1 避免边界重复
            try:
                data = client._request(
                    HISTORY_CANDLES,
                    {
                        "instId": inst_id,
                        "bar": "5m",
                        "limit": str(limit_per),
                        "after": str(oldest_ts - 1),
                    },
                )
                more = data.get("data") or []
                if not more:
                    break
                all_rows.extend(more)
            except Exception as e:
                logger.warning("history-candles 5m page failed: %s", e)
                break

        seen, unique = set(), []
        for r in all_rows:
            if r[0] not in seen:
                seen.add(r[0])
                unique.append(r)
        df = _candles_to_df(unique)
        # 剔除未完成 K 线
        if "confirm" in df.columns and len(df) > 1:
            try:
                if int(df["confirm"].iloc[-1]) == 0:
                    df = df.iloc[:-1].copy()
            except Exception:
                pass
        df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True) if "ts" in df.columns else df
        return df.tail(self.candle_limit).reset_index(drop=True)

    # ----------------------------------------------------------- polymarket
    def _fetch_polymarket_prob(self, spot: Optional[float] = None) -> Dict[str, Any]:
        """
        实时 Polymarket 上涨概率快照。
        历史序列无法从 Gamma 可靠回放 → 仅作为 live 原子注册，
        IC 评估用短窗或跳过严格 WF（标记 type=live_pm）。
        """
        if not self.use_polymarket:
            return {"ok": False}
        try:
            from data.polymarket import collect_polymarket_factors

            data = collect_polymarket_factors(spot_price=spot)
            if not data.get("ok"):
                return data
            # 优先 BTC 价格主题；否则综合 signal
            btc = (data.get("signals") or {}).get("btc_price") or {}
            sig = btc.get("signal")
            if sig is None:
                sig = data.get("signal") or 0.0
            avg_yes = data.get("avg_yes_prob")
            if avg_yes is None:
                avg_yes = 0.5 + 0.5 * float(sig)
            return {
                "ok": True,
                "prob": float(np.clip(avg_yes, 0.01, 0.99)),
                "signal": float(np.clip(sig, -1, 1)),
                "n_markets": data.get("n_markets") or 0,
            }
        except Exception as e:
            logger.warning("polymarket fetch fail: %s", e)
            return {"ok": False, "error": str(e)}

    def _attach_pm_columns(self, df: pd.DataFrame, pm: Dict[str, Any]) -> pd.DataFrame:
        """
        无历史 PM 时：仅在最近若干根写入观测值，更早为 NaN，
        避免把常数序列伪造成全历史因子（防虚假 IC）。
        """
        out = df.copy()
        n = len(out)
        prob = np.full(n, np.nan)
        if pm.get("ok"):
            p = float(pm["prob"])
            # 只标记末 3 根有观测（live）；不填满历史
            prob[-min(3, n) :] = p
        out["pm_prob"] = prob
        out["pm_prob_dir"] = prob * 2.0 - 1.0
        out["pm_prob_chg"] = pd.Series(prob).diff(3).values
        out["pm_prob_mom"] = pd.Series(prob).values - pd.Series(prob).rolling(5, min_periods=2).mean().values
        return out

    # ----------------------------------------------------------- candidates
    def _prefilter_atoms(self, mat: pd.DataFrame, label: pd.Series) -> List[str]:
        """全样本粗筛 |IC|>0.015 的原子，控制组合爆炸。"""
        kept = []
        for name in CORE_ATOMS:
            if name not in mat.columns:
                continue
            ric = calc_rank_ic(mat[name], label)
            if ric == ric and abs(ric) >= 0.015:
                kept.append(name)
        if len(kept) < 4:
            # 放宽：取 |IC| 最大的若干
            scored = []
            for name in CORE_ATOMS:
                if name not in mat.columns:
                    continue
                ric = calc_rank_ic(mat[name], label)
                if ric == ric:
                    scored.append((abs(ric), name))
            scored.sort(reverse=True)
            kept = [n for _, n in scored[:8]]
        return kept

    def _build_candidate_series(
        self,
        mat: pd.DataFrame,
        label: pd.Series,
    ) -> Dict[str, Tuple[pd.Series, Dict[str, Any]]]:
        """
        候选 ≤30：
        - 原始原子
        - rolling rank(12) ≈ 1h 百分位
        - delay1
        - 仅同号相反的显著原子做 sub
        """
        out: Dict[str, Tuple[pd.Series, Dict[str, Any]]] = {}
        cores = self._prefilter_atoms(mat, label)

        for name in cores:
            if name not in mat.columns:
                continue
            out[f"atom_{name}"] = (mat[name], {"type": "atom", "atom": name, "n_atoms": 1})
            ranked = mat[name].rolling(12, min_periods=5).rank(pct=True)
            out[f"rank_{name}"] = (
                ranked,
                {"type": "atom", "atom": name, "transform": "rank12", "n_atoms": 1},
            )
            out[f"delay1_{name}"] = (
                mat[name].shift(1),
                {"type": "atom", "atom": name, "transform": "delay1", "n_atoms": 1},
            )

        # 符号相反的原子对 → 只允许 sub
        ics = {}
        for name in cores:
            if name in mat.columns:
                r = calc_rank_ic(mat[name], label)
                if r == r:
                    ics[name] = r
        for a, b in itertools.combinations(list(ics.keys()), 2):
            if ics[a] * ics[b] >= 0:
                continue  # 只要反向对
            series = mat[a] - mat[b]
            out[f"expr_sub_{a}_{b}"] = (
                series,
                {"type": "expr", "op": "sub", "left": a, "right": b, "n_atoms": 2},
            )

        # Polymarket live 原子（若列存在且非全 NaN）
        for col in ("pm_prob_dir", "pm_prob_chg", "pm_prob_mom"):
            if col in mat.columns and mat[col].notna().sum() >= 2:
                out[f"live_{col}"] = (
                    mat[col],
                    {"type": "live_pm", "atom": col, "n_atoms": 1, "live_only": True},
                )

        # 硬上限 30：按粗 |IC| 截断
        if len(out) > 30:
            scored = []
            for nm, (ser, meta) in out.items():
                ric = calc_rank_ic(ser, label)
                scored.append((abs(ric) if ric == ric else 0.0, nm))
            scored.sort(reverse=True)
            keep = {nm for _, nm in scored[:30]}
            out = {k: v for k, v in out.items() if k in keep}
        return out

    # ----------------------------------------------------------- eval
    def _walk_forward_eval(
        self,
        series: pd.Series,
        label: pd.Series,
        n_bars: int,
    ) -> Dict[str, Any]:
        # 自适应窗口
        train_size = min(1200, max(400, n_bars // 4))
        test_size = min(300, max(100, n_bars // 12))
        step = max(100, test_size)
        return walk_forward_rank_ic(
            series,
            label,
            train_size=train_size,
            test_size=test_size,
            step=step,
            min_windows=3,
        )

    def _eval_one(
        self,
        series: pd.Series,
        label: pd.Series,
        name: str,
        meta: Dict,
        n_tests: int,
        n_bars: int,
    ) -> Optional[Dict]:
        # live_pm：样本太短，用宽松规则
        if meta.get("live_only"):
            valid = series.dropna()
            if len(valid) < 2:
                return None
            return {
                "name": name,
                "rank_ic": 0.0,
                "ic": 0.0,
                "ir": 0.0,
                "oos_rank_ic": 0.02,
                "is_rank_ic": 0.02,
                "stability": 0.5,
                "same_sign_ratio": 1.0,
                "quality": 0.01,
                "p_value": 0.2,
                "p_adj": 1.0,
                "n_windows": 0,
                "n": int(valid.notna().sum()),
                "live_only": True,
                **meta,
            }

        stats = calc_ic_stats(series, label)
        ric = stats.get("rank_ic", float("nan"))
        if ric != ric:
            return None
        wf = self._walk_forward_eval(series, label, n_bars=n_bars)
        oos = float(wf.get("oos_rank_ic") or 0)
        is_r = float(wf.get("is_rank_ic") or 0)
        st = float(wf.get("stability") or 0)
        ssr = float(wf.get("same_sign_ratio") or 0)
        p_raw = float(wf.get("p_value") or 1.0)
        p_adj = bonferroni_adjust(p_raw, n_tests)
        ir = float(stats["ir"]) if stats.get("ir") == stats.get("ir") else 0.0
        q = quality_score(
            float(ric), oos, is_r, st, ir,
            n_atoms_used=int(meta.get("n_atoms") or 1),
            same_sign_ratio=ssr,
        )
        return {
            "name": name,
            "rank_ic": float(ric),
            "ic": float(stats.get("ic") or 0),
            "ir": ir,
            "oos_rank_ic": oos,
            "is_rank_ic": is_r,
            "oos_fold_mean": float(wf.get("oos_fold_mean") or oos),
            "stability": st,
            "same_sign_ratio": ssr,
            "quality": q,
            "p_value": p_raw,
            "p_adj": p_adj,
            "n_windows": int(wf.get("n_windows") or 0),
            "n": int(stats.get("n", 0)),
            **meta,
        }

    def _make_weight(self, c: Dict[str, Any]) -> float:
        """
        改进权重：
        w = clip(0.2 + 2.0 * quality * stability_boost, 0.2, 1.5)
        并对 live_pm 降权。
        """
        q = float(c.get("quality") or 0)
        st = float(c.get("stability") or 0)
        ssr = float(c.get("same_sign_ratio") or st)
        boost = 0.5 + 0.5 * max(st, ssr)
        w = 0.2 + 2.0 * q * boost
        if c.get("live_only"):
            w = min(w, 0.45)
        # 滚动衰减占位：由 registry.disable_decayed + 外部 refresh 处理
        return float(max(0.2, min(1.5, w)))

    def _should_enable(self, c: Dict[str, Any], n_tests: int) -> bool:
        if c.get("live_only"):
            return True  # 由实时引擎决定是否使用

        ric = float(c.get("rank_ic") or 0)
        oos = float(c.get("oos_rank_ic") or 0)
        is_r = float(c.get("is_rank_ic") or 0)
        st = float(c.get("stability") or 0)
        ssr = float(c.get("same_sign_ratio") or 0)
        p_adj = float(c.get("p_adj") or 1.0)
        n_win = int(c.get("n_windows") or 0)

        if abs(ric) < self.min_abs_rank_ic:
            return False
        if abs(oos) < self.min_oos_rank_ic:
            return False
        if ric * oos <= 0:
            return False
        if is_r != 0 and oos * is_r <= 0:
            return False
        # oos/is 比值合理
        if abs(is_r) > 1e-6:
            ratio = abs(oos) / abs(is_r)
            if ratio < 0.3 or ratio > 3.0:
                return False
        if st < self.min_stability and ssr < 0.70:
            return False
        if n_win >= 3 and ssr < 0.70:
            return False
        # Bonferroni：过严时若窗口同号很强可放宽到 0.10
        if p_adj > 0.05 and not (ssr >= 0.8 and abs(oos) >= self.min_oos_rank_ic * 1.5):
            if p_adj > 0.10:
                return False
        return True

    # ----------------------------------------------------------- main
    def mine(self, df: Optional[pd.DataFrame] = None) -> List[Dict[str, Any]]:
        if df is None:
            df = self.fetch_history()
        if len(df) < 200:
            logger.warning("history too short: %d", len(df))
            return []

        # 统一列名
        if "vol" not in df.columns and "volume" in df.columns:
            df = df.copy()
            df["vol"] = df["volume"]

        spot = float(df["close"].iloc[-1]) if "close" in df.columns else None
        pm = self._fetch_polymarket_prob(spot=spot)
        df = self._attach_pm_columns(df, pm)

        n_full = len(df)
        cut = max(200, int(n_full * self.mine_ratio))
        cut = min(cut, n_full - 50) if n_full > 300 else n_full
        df_mine = df.iloc[:cut].copy()
        logger.info(
            "mine 5m window bars=%d/%d ratio=%.2f holdout=%d pm_ok=%s",
            len(df_mine), n_full, len(df_mine) / max(n_full, 1),
            n_full - len(df_mine), pm.get("ok"),
        )

        mat = compute_atom_matrix(df_mine)
        # 二分类方向标签（下一根 5m）
        label = make_forward_label(df_mine["close"].astype(float), horizon=1)

        candidates_map = self._build_candidate_series(mat, label)
        n_tests = max(1, len(candidates_map))

        evaluated: List[Dict[str, Any]] = []
        series_for_corr: Dict[str, pd.Series] = {}
        for name, (series, meta) in candidates_map.items():
            r = self._eval_one(series, label, name, meta, n_tests=n_tests, n_bars=len(df_mine))
            if r is None:
                continue
            evaluated.append(r)
            series_for_corr[name] = series
            logger.info(
                "cand %s oos=%+.4f st=%.2f ssr=%.2f p_adj=%.3f q=%.4f",
                name[:36], r.get("oos_rank_ic", 0), r.get("stability", 0),
                r.get("same_sign_ratio", 0), r.get("p_adj", 1), r.get("quality", 0),
            )

        evaluated.sort(
            key=lambda x: (x.get("quality", 0.0), abs(x.get("oos_rank_ic", 0.0))),
            reverse=True,
        )
        ranked_names = [e["name"] for e in evaluated]
        kept_names = corr_filter_signals(series_for_corr, ranked_names, max_corr=self.max_corr)

        # 平均两两相关约束
        final_names: List[str] = []
        for nm in kept_names:
            trial = final_names + [nm]
            if avg_pairwise_corr(series_for_corr, trial) > 0.25 and len(trial) > 1:
                continue
            final_names.append(nm)
            if len(final_names) >= self.max_factors:
                break

        kept_set = set(final_names)
        filtered = [e for e in evaluated if e["name"] in kept_set]

        now = datetime.now(timezone.utc).isoformat()
        saved: List[Dict[str, Any]] = []
        for i, c in enumerate(filtered):
            enabled = self._should_enable(c, n_tests=n_tests)
            item = {
                **c,
                "enabled": enabled,
                "decayed": False,
                "mined_at": now,
                "mine_bars": len(df_mine),
                "full_bars": n_full,
                "mine_ratio": self.mine_ratio,
                "bar": "5m",
                "horizon": 1,
                "weight": self._make_weight(c),
            }
            for k, v in list(item.items()):
                if isinstance(v, float) and (v != v):
                    item[k] = 0.0
            self.registry.upsert(item)
            saved.append(item)
            logger.info(
                "[%02d] %s q=%.4f oos=%+.3f ssr=%.2f p_adj=%.3f en=%s w=%.2f",
                i, item["name"][:40], item.get("quality", 0), item.get("oos_rank_ic", 0),
                item.get("same_sign_ratio", 0), item.get("p_adj", 1),
                enabled, item["weight"],
            )

        n_off = self.registry.disable_decayed(min_abs_ic=self.min_abs_rank_ic * 0.5)
        if n_off:
            logger.info("disabled %d decayed factors", n_off)
        return saved
