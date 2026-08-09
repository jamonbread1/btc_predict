"""因子挖掘器（5m · Walk-Forward · FDR · force_top_k）。"""
from __future__ import annotations
import itertools, logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from .atoms import ATOM_NAMES, compute_atom_matrix
from .evaluate import (
    avg_pairwise_corr, bonferroni_adjust, calc_ic_stats, calc_rank_ic,
    corr_filter_signals, fdr_bh_adjust, make_forward_label, quality_score, walk_forward_rank_ic,
)
from .registry import FactorRegistry
logger = logging.getLogger("factors.miner")
CORE_ATOMS = [
    "ret_1", "ret_4", "ret_8", "ret_12", "ret_24", "mom_accel_4_12",
    "vol_chg_4", "vol_chg_12", "vol_ratio_4_12", "vol_z_24",
    "rv_4", "rv_12", "rv_ratio_4_24", "atr_pct_14",
    "ma_dev_20", "ma_dev_48", "ma_slope_20",
    "rsi_dev_6", "rsi_dev_14", "bb_pos_20", "macd_hist_norm",
    "range_pos_12", "range_pos_48", "vwap_dev_20",
    "ret_z_12", "ret_z_48", "ret_skew_24",
    "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "streak_up",
    "amihud_12", "kyle_proxy_12", "cvd_chg_12", "buy_pressure_12", "delta_z_24",
]

class FactorMiner:
    def __init__(self, min_abs_rank_ic=0.018, min_oos_rank_ic=0.012, min_stability=0.45,
                 max_factors=16, candle_limit=8000, max_corr=0.55, mine_ratio=0.75,
                 use_polymarket=True, fdr_alpha=0.15, force_top_k=4, max_candidates=50):
        self.min_abs_rank_ic = min_abs_rank_ic
        self.min_oos_rank_ic = min_oos_rank_ic
        self.min_stability = min_stability
        self.max_factors = max_factors
        self.candle_limit = max(500, int(candle_limit))
        self.max_corr = max_corr
        self.mine_ratio = float(min(0.90, max(0.55, mine_ratio)))
        self.use_polymarket = use_polymarket
        self.fdr_alpha = float(fdr_alpha)
        self.force_top_k = int(max(0, force_top_k))
        self.max_candidates = int(max(20, max_candidates))
        self.registry = FactorRegistry()

    def fetch_history(self, inst_id="BTC-USDT-SWAP"):
        df = self._load_local_5m()
        if df is not None and len(df) >= 300:
            logger.info("mine data source=okx_history/bars.db n=%d", len(df))
            return df.tail(self.candle_limit).reset_index(drop=True)
        df = self._fetch_okx_5m(inst_id=inst_id)
        logger.info("mine data source=okx_api_5m n=%d", len(df))
        return df

    def _load_local_5m(self):
        try:
            from data.history_store import load_ohlcv
            df = load_ohlcv(symbol="BTC-USDT-SWAP", bar="5m", limit=self.candle_limit)
            if df is None or df.empty:
                return None
            out = df.rename(columns={"ts": "timestamp"}) if "timestamp" not in df.columns else df.copy()
            if "vol" not in out.columns and "volume" in out.columns:
                out["vol"] = out["volume"]
            tcol = "timestamp" if "timestamp" in out.columns else ("ts" if "ts" in out.columns else None)
            out = out.dropna(subset=["open", "high", "low", "close"])
            if tcol:
                out = out.drop_duplicates(subset=[tcol], keep="last").sort_values(tcol).reset_index(drop=True)
            return out
        except Exception as e:
            logger.warning("local 5m load fail: %s", e)
            return None

    def _fetch_okx_5m(self, inst_id="BTC-USDT-SWAP"):
        from okx import OKXClient
        from okx.endpoints import HISTORY_CANDLES
        from data.live_fetcher import _candles_to_df
        client = OKXClient()
        limit_per, all_rows = 300, []
        all_rows.extend(client.get_candles(inst_id=inst_id, bar="5m", limit=limit_per))
        for _ in range(max(0, (self.candle_limit - 1) // limit_per)):
            if not all_rows:
                break
            oldest_ts = min(int(r[0]) for r in all_rows)
            try:
                data = client._request(HISTORY_CANDLES, {"instId": inst_id, "bar": "5m", "limit": str(limit_per), "after": str(oldest_ts - 1)})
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
                seen.add(r[0]); unique.append(r)
        df = _candles_to_df(unique)
        if "confirm" in df.columns and len(df) > 1:
            try:
                if int(df["confirm"].iloc[-1]) == 0:
                    df = df.iloc[:-1].copy()
            except Exception:
                pass
        if "ts" in df.columns:
            df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
        return df.tail(self.candle_limit).reset_index(drop=True)

    def _fetch_polymarket_prob(self, spot=None):
        if not self.use_polymarket:
            return {"ok": False}
        try:
            from data.polymarket import collect_polymarket_factors
            data = collect_polymarket_factors(spot_price=spot)
            if not data.get("ok"):
                return data
            btc = (data.get("signals") or {}).get("btc_price") or {}
            sig = btc.get("signal") if btc.get("signal") is not None else (data.get("signal") or 0.0)
            avg_yes = data.get("avg_yes_prob")
            if avg_yes is None:
                avg_yes = 0.5 + 0.5 * float(sig)
            return {"ok": True, "prob": float(np.clip(avg_yes, 0.01, 0.99)), "signal": float(np.clip(sig, -1, 1)), "n_markets": data.get("n_markets") or 0}
        except Exception as e:
            logger.warning("polymarket fetch fail: %s", e)
            return {"ok": False, "error": str(e)}

    def _attach_pm_columns(self, df, pm):
        out, n = df.copy(), len(df)
        prob = np.full(n, np.nan)
        if pm.get("ok"):
            prob[-min(3, n):] = float(pm["prob"])
        out["pm_prob"] = prob
        out["pm_prob_dir"] = prob * 2.0 - 1.0
        out["pm_prob_chg"] = pd.Series(prob).diff(3).values
        out["pm_prob_mom"] = pd.Series(prob).values - pd.Series(prob).rolling(5, min_periods=2).mean().values
        return out

    def _prefilter_atoms(self, mat, label):
        kept = []
        for name in CORE_ATOMS:
            if name not in mat.columns:
                continue
            ric = calc_rank_ic(mat[name], label)
            if ric == ric and abs(ric) >= 0.012:
                kept.append(name)
        if len(kept) < 6:
            scored = [(abs(calc_rank_ic(mat[n], label)), n) for n in CORE_ATOMS if n in mat.columns]
            scored = [(a, b) for a, b in scored if a == a]
            scored.sort(reverse=True)
            kept = [n for _, n in scored[:12]]
        return kept

    def _build_candidate_series(self, mat, label):
        out, cores = {}, self._prefilter_atoms(mat, label)
        for name in cores:
            if name not in mat.columns:
                continue
            out[f"atom_{name}"] = (mat[name], {"type": "atom", "atom": name, "n_atoms": 1})
            out[f"rank_{name}"] = (mat[name].rolling(12, min_periods=5).rank(pct=True), {"type": "atom", "atom": name, "transform": "rank12", "n_atoms": 1})
            out[f"delay1_{name}"] = (mat[name].shift(1), {"type": "atom", "atom": name, "transform": "delay1", "n_atoms": 1})
            out[f"neg_{name}"] = (-mat[name], {"type": "atom", "atom": name, "transform": "neg", "n_atoms": 1, "sign_flip": True})
        ics = {n: calc_rank_ic(mat[n], label) for n in cores if n in mat.columns}
        ics = {k: v for k, v in ics.items() if v == v}
        for a, b in itertools.combinations(list(ics.keys()), 2):
            if ics[a] * ics[b] >= 0:
                continue
            out[f"expr_sub_{a}_{b}"] = (mat[a] - mat[b], {"type": "expr", "op": "sub", "left": a, "right": b, "n_atoms": 2})
        for col in ("pm_prob_dir", "pm_prob_chg", "pm_prob_mom"):
            if col in mat.columns and mat[col].notna().sum() >= 2:
                out[f"live_{col}"] = (mat[col], {"type": "live_pm", "atom": col, "n_atoms": 1, "live_only": True})
        if len(out) > self.max_candidates:
            scored = []
            for nm, (ser, meta) in out.items():
                ric = calc_rank_ic(ser, label)
                scored.append((abs(ric) if ric == ric else 0.0, nm))
            scored.sort(reverse=True)
            keep = {nm for _, nm in scored[: self.max_candidates]}
            out = {k: v for k, v in out.items() if k in keep}
        return out

    def _walk_forward_eval(self, series, label, n_bars):
        train_size = min(1200, max(400, n_bars // 4))
        test_size = min(300, max(100, n_bars // 12))
        return walk_forward_rank_ic(series, label, train_size=train_size, test_size=test_size, step=max(100, test_size), min_windows=3)

    def _eval_one(self, series, label, name, meta, n_tests, n_bars):
        if meta.get("live_only"):
            valid = series.dropna()
            if len(valid) < 2:
                return None
            return {"name": name, "rank_ic": 0.0, "ic": 0.0, "ir": 0.0, "oos_rank_ic": 0.02, "is_rank_ic": 0.02,
                    "stability": 0.5, "same_sign_ratio": 1.0, "quality": 0.01, "p_value": 0.2, "p_adj": 1.0,
                    "q_fdr": 1.0, "n_windows": 0, "n": int(valid.notna().sum()), "live_only": True, **meta}
        stats = calc_ic_stats(series, label)
        ric = stats.get("rank_ic", float("nan"))
        if ric != ric:
            return None
        wf = self._walk_forward_eval(series, label, n_bars=n_bars)
        oos, is_r = float(wf.get("oos_rank_ic") or 0), float(wf.get("is_rank_ic") or 0)
        st, ssr = float(wf.get("stability") or 0), float(wf.get("same_sign_ratio") or 0)
        p_raw = float(wf.get("p_value") or 1.0)
        p_adj = bonferroni_adjust(p_raw, n_tests)
        ir = float(stats["ir"]) if stats.get("ir") == stats.get("ir") else 0.0
        q = quality_score(float(ric), oos, is_r, st, ir, n_atoms_used=int(meta.get("n_atoms") or 1), same_sign_ratio=ssr)
        return {"name": name, "rank_ic": float(ric), "ic": float(stats.get("ic") or 0), "ir": ir,
                "oos_rank_ic": oos, "is_rank_ic": is_r, "oos_fold_mean": float(wf.get("oos_fold_mean") or oos),
                "stability": st, "same_sign_ratio": ssr, "quality": q, "p_value": p_raw, "p_adj": p_adj,
                "q_fdr": p_adj, "n_windows": int(wf.get("n_windows") or 0), "n": int(stats.get("n", 0)), **meta}

    def _make_weight(self, c):
        q, st = float(c.get("quality") or 0), float(c.get("stability") or 0)
        ssr = float(c.get("same_sign_ratio") or st)
        w = 0.2 + 2.0 * q * (0.5 + 0.5 * max(st, ssr))
        if c.get("live_only"):
            w = min(w, 0.45)
        if c.get("forced"):
            w = min(w, 0.55)
        return float(max(0.15, min(1.5, w)))

    def _should_enable(self, c, n_tests):
        if c.get("live_only"):
            return True
        ric, oos = float(c.get("rank_ic") or 0), float(c.get("oos_rank_ic") or 0)
        is_r, st, ssr = float(c.get("is_rank_ic") or 0), float(c.get("stability") or 0), float(c.get("same_sign_ratio") or 0)
        p_adj, q_fdr = float(c.get("p_adj") or 1.0), float(c.get("q_fdr") or 1.0)
        n_win = int(c.get("n_windows") or 0)
        if abs(ric) < self.min_abs_rank_ic or abs(oos) < self.min_oos_rank_ic:
            return False
        if ric * oos <= 0:
            return False
        if is_r != 0 and oos * is_r <= 0:
            return False
        if abs(is_r) > 1e-6:
            ratio = abs(oos) / abs(is_r)
            if ratio < 0.25 or ratio > 4.0:
                return False
        if st < self.min_stability and ssr < 0.65:
            return False
        if n_win >= 3 and ssr < 0.60:
            return False
        if q_fdr <= self.fdr_alpha or p_adj <= 0.10:
            return True
        if ssr >= 0.75 and abs(oos) >= self.min_oos_rank_ic * 1.3:
            return True
        return False

    def mine(self, df=None):
        if df is None:
            df = self.fetch_history()
        if len(df) < 200:
            logger.warning("history too short: %d", len(df))
            return []
        if "vol" not in df.columns and "volume" in df.columns:
            df = df.copy(); df["vol"] = df["volume"]
        spot = float(df["close"].iloc[-1]) if "close" in df.columns else None
        pm = self._fetch_polymarket_prob(spot=spot)
        df = self._attach_pm_columns(df, pm)
        n_full = len(df)
        cut = max(200, int(n_full * self.mine_ratio))
        cut = min(cut, n_full - 50) if n_full > 300 else n_full
        df_mine = df.iloc[:cut].copy()
        logger.info("mine 5m window bars=%d/%d atoms=%d", len(df_mine), n_full, len(ATOM_NAMES))
        mat = compute_atom_matrix(df_mine)
        label = make_forward_label(df_mine["close"].astype(float), horizon=1)
        candidates_map = self._build_candidate_series(mat, label)
        n_tests = max(1, len(candidates_map))
        evaluated, series_for_corr = [], {}
        for name, (series, meta) in candidates_map.items():
            r = self._eval_one(series, label, name, meta, n_tests=n_tests, n_bars=len(df_mine))
            if r is None:
                continue
            evaluated.append(r)
            series_for_corr[name] = series
        p_list = [float(e.get("p_value") or 1.0) for e in evaluated]
        for e, qv in zip(evaluated, fdr_bh_adjust(p_list, alpha=self.fdr_alpha)):
            e["q_fdr"] = float(qv)
        evaluated.sort(key=lambda x: (x.get("quality", 0.0), abs(x.get("oos_rank_ic", 0.0))), reverse=True)
        kept_names = corr_filter_signals(series_for_corr, [e["name"] for e in evaluated], max_corr=self.max_corr)
        final_names = []
        for nm in kept_names:
            trial = final_names + [nm]
            if avg_pairwise_corr(series_for_corr, trial) > 0.30 and len(trial) > 1:
                continue
            final_names.append(nm)
            if len(final_names) >= self.max_factors:
                break
        filtered = [e for e in evaluated if e["name"] in set(final_names)]
        now, saved, n_enabled = datetime.now(timezone.utc).isoformat(), [], 0
        for i, c in enumerate(filtered):
            enabled = self._should_enable(c, n_tests=n_tests)
            if enabled:
                n_enabled += 1
            item = {**c, "enabled": enabled, "forced": False, "decayed": False, "mined_at": now,
                    "mine_bars": len(df_mine), "full_bars": n_full, "mine_ratio": self.mine_ratio,
                    "bar": "5m", "horizon": 1, "weight": self._make_weight(c)}
            for k, v in list(item.items()):
                if isinstance(v, float) and (v != v):
                    item[k] = 0.0
            self.registry.upsert(item)
            saved.append(item)
            logger.info("[%02d] %s oos=%+.3f q_fdr=%.3f en=%s", i, item["name"][:36], item.get("oos_rank_ic", 0), item.get("q_fdr", 1), enabled)
        if n_enabled == 0 and self.force_top_k > 0:
            pool = [x for x in evaluated if not x.get("live_only")]
            pool.sort(key=lambda x: (x.get("quality", 0), abs(x.get("oos_rank_ic") or 0)), reverse=True)
            forced = 0
            for c in pool:
                if forced >= self.force_top_k:
                    break
                if abs(float(c.get("oos_rank_ic") or 0)) < self.min_oos_rank_ic * 0.5:
                    continue
                if float(c.get("rank_ic") or 0) * float(c.get("oos_rank_ic") or 0) <= 0:
                    continue
                item = {**c, "enabled": True, "forced": True, "decayed": False, "mined_at": now,
                        "mine_bars": len(df_mine), "full_bars": n_full, "mine_ratio": self.mine_ratio,
                        "bar": "5m", "horizon": 1, "weight": self._make_weight({**c, "forced": True})}
                for k, v in list(item.items()):
                    if isinstance(v, float) and (v != v):
                        item[k] = 0.0
                self.registry.upsert(item)
                saved.append(item)
                forced += 1
                logger.info("FORCE enable %s oos=%+.3f", item["name"][:40], item.get("oos_rank_ic", 0))
        self.registry.disable_decayed(min_abs_ic=self.min_abs_rank_ic * 0.4)
        return saved
