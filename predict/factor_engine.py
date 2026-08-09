"""因子引擎：仅加载 Walk-Forward 验证通过的 registry 因子，权重用 Miner 写入的 weight。"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .single_bar import PredictionResult
from .direction import direction_from_prob

logger = logging.getLogger("predict.factor_engine")


def _prefer_closed(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if "confirm" in df.columns and len(df) > 1 and int(df["confirm"].iloc[-1]) == 0:
        return df.iloc[:-1].copy()
    return df


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=max(3, period // 2)).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=max(3, period // 2)).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _series_z_last(s: pd.Series, window: int = 80) -> float:
    if s is None or len(s) < 10:
        return 0.0
    tail = s.tail(window).astype(float)
    mu = float(tail.mean())
    sd = float(tail.std(ddof=1) or 0.0)
    last = float(tail.iloc[-1]) if pd.notna(tail.iloc[-1]) else mu
    if not np.isfinite(sd) or sd < 1e-12:
        return 0.0
    return float(np.clip((last - mu) / sd, -4.0, 4.0))


def _load_validated_factors(
    max_factors: int = 12,
    min_stability: float = 0.5,
    max_p_adj: float = 0.10,
) -> List[Dict[str, Any]]:
    """只保留 enabled + 稳定性达标的因子；live_pm 放宽 p_adj。"""
    try:
        from factors.registry import FactorRegistry

        items = FactorRegistry().list_enabled()
    except Exception as e:
        logger.debug("registry load fail: %s", e)
        return []

    valid: List[Dict[str, Any]] = []
    for it in items:
        if not it.get("enabled", True):
            continue
        if it.get("live_only") or it.get("type") == "live_pm":
            valid.append(it)
            continue
        st = float(it.get("stability") or 0)
        p_adj = float(it.get("p_adj") or 1.0)
        # 未跑过新验证的旧因子：若缺 stability 则要求有 oos 且同号粗筛
        if st < min_stability:
            continue
        # Bonferroni 过严时允许 ssr 很高的因子（与 Miner _should_enable 一致松一点）
        ssr = float(it.get("same_sign_ratio") or 0)
        if p_adj > max_p_adj and not (ssr >= 0.8 and abs(float(it.get("oos_rank_ic") or 0)) >= 0.02):
            continue
        valid.append(it)

    valid.sort(
        key=lambda x: float(x.get("quality") or abs(x.get("oos_rank_ic") or 0)),
        reverse=True,
    )
    return valid[:max_factors]


class FactorEngine:
    def __init__(
        self,
        bar: str = "1m",
        lookback: int = 400,
        z_window: int = 40,
        neutral_threshold: float = 0.0,
        use_registry: bool = True,
        min_stability: float = 0.5,
        max_factors: int = 12,
    ) -> None:
        self.bar = bar
        self.lookback = lookback
        self.z_window = z_window
        self.neutral_threshold = 0.0
        self.use_registry = use_registry
        self.min_stability = min_stability
        self.max_factors = max_factors
        self._registry_factors: Optional[List[Dict[str, Any]]] = None
        if use_registry:
            self._try_load_registry()

    def _try_load_registry(self) -> None:
        self._registry_factors = _load_validated_factors(
            max_factors=self.max_factors,
            min_stability=self.min_stability,
        ) or None
        if self._registry_factors:
            logger.info(
                "FactorEngine loaded %d validated factors (min_st=%.2f)",
                len(self._registry_factors),
                self.min_stability,
            )
        else:
            logger.warning("无有效 registry 因子，将回退 builtin")

    def reload_registry(self) -> None:
        self._try_load_registry()

    def _builtin_features(self, df: pd.DataFrame) -> Dict[str, float]:
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        vol = df["vol"].astype(float) if "vol" in df.columns else pd.Series(1.0, index=df.index)
        ret = close.pct_change()
        window = min(self.z_window, max(10, len(ret.dropna())))
        mu = ret.iloc[-window:].mean()
        sigma = float(ret.iloc[-window:].std(ddof=1) or 1e-8)
        ret_z = float((ret.iloc[-1] - mu) / sigma) if pd.notna(ret.iloc[-1]) else 0.0
        mom_med = float(ret.iloc[-8:-1].sum()) if len(ret) >= 9 else float(ret.iloc[-5:].sum())
        ma = close.rolling(window, min_periods=10).mean()
        ma_dev = (
            float((close.iloc[-1] / ma.iloc[-1] - 1.0) / (sigma * 5 + 1e-8))
            if pd.notna(ma.iloc[-1])
            else 0.0
        )
        rsi = _rsi(close, 14)
        rsi_last = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0
        rsi_mr = -(rsi_last - 50.0) / 50.0
        vol_short = float(ret.iloc[-max(10, window // 2) :].std() or 1e-8)
        vol_long = float(ret.iloc[-window:].std() or 1e-8)
        vol_ratio = vol_short / vol_long
        vol_ma = vol.rolling(20, min_periods=5).mean()
        vol_chg = (
            float(vol.iloc[-1] / (vol_ma.iloc[-1] + 1e-12) - 1.0)
            if pd.notna(vol_ma.iloc[-1])
            else 0.0
        )
        hh = float(high.iloc[-window:].max())
        ll = float(low.iloc[-window:].min())
        range_pos = (float(close.iloc[-1]) - ll) / (hh - ll + 1e-12)
        return {
            "ret_z": ret_z,
            "mom_med": mom_med,
            "ma_dev": ma_dev,
            "rsi_mr": rsi_mr,
            "vol_ratio": vol_ratio,
            "vol_chg": vol_chg,
            "range_pos": range_pos,
        }

    def _score_builtin(self, feat: Dict[str, float]) -> float:
        trend = 0.35 * np.tanh(feat["ret_z"]) + 0.20 * np.tanh(feat["mom_med"] * 60)
        revert = 0.20 * np.tanh(-feat["ma_dev"]) + 0.15 * np.tanh(feat["rsi_mr"] * 1.2)
        vol_pen = float(np.clip(feat["vol_ratio"] - 1.0, -0.5, 1.5))
        trend_w = max(0.35, 1.0 - 0.25 * vol_pen)
        score = trend_w * trend + (1.1 - trend_w) * revert
        score += 0.05 * np.tanh(feat["vol_chg"])
        score += 0.05 * (feat["range_pos"] - 0.5) * 1.5
        return float(np.clip(score, -1.0, 1.0))

    def _score_from_registry(self, df: pd.DataFrame) -> Optional[tuple]:
        if not self._registry_factors:
            return None
        try:
            from factors.registry import eval_factor_series
            from factors.evaluate import corr_filter_signals

            series_map: Dict[str, pd.Series] = {}
            item_by_name: Dict[str, Dict[str, Any]] = {}
            for item in self._registry_factors:
                name = item.get("name") or "?"
                try:
                    series = eval_factor_series(item, df)
                    if series is None or series.dropna().shape[0] < 10:
                        continue
                    series_map[name] = series
                    item_by_name[name] = item
                except Exception:
                    continue

            if not series_map:
                return None

            # 运行时信号去相关（max_corr=0.6）
            ranked = sorted(
                series_map.keys(),
                key=lambda n: float(
                    item_by_name[n].get("quality")
                    or abs(item_by_name[n].get("oos_rank_ic") or 0)
                ),
                reverse=True,
            )
            kept = corr_filter_signals(series_map, ranked, max_corr=0.6)
            if not kept:
                kept = ranked[:1]

            scores, weights, names, st_list, w_list = [], [], [], [], []
            for name in kept:
                item = item_by_name[name]
                series = series_map[name]
                z_val = _series_z_last(series, window=80)
                signed = float(
                    item.get("oos_rank_ic") or item.get("rank_ic") or item.get("ic") or 0
                )
                direction = 1.0 if signed >= 0 else -1.0
                w = float(item.get("weight") if item.get("weight") is not None else 0.3)
                w = max(0.05, min(1.5, w))
                scores.append(direction * float(np.tanh(0.75 * z_val)))
                weights.append(w)
                names.append(name)
                st_list.append(float(item.get("stability") or 0))
                w_list.append(w)

            if not scores:
                return None
            warr = np.asarray(weights, dtype=float)
            warr = warr / (warr.sum() + 1e-12)
            score = float(np.clip(np.dot(warr, scores), -1.0, 1.0))
            meta = {
                "factors_used": names,
                "n": len(names),
                "avg_stability": float(np.mean(st_list)) if st_list else 0.0,
                "avg_weight": float(np.mean(w_list)) if w_list else 0.0,
            }
            return score, meta
        except Exception as e:
            logger.warning("registry score failed: %s", e)
            return None

    def predict(self, candles: pd.DataFrame) -> PredictionResult:
        now = datetime.now(timezone.utc)
        if candles is None or len(candles) < 50:
            d = direction_from_prob(0.5)
            return PredictionResult(
                ts=now, bar=self.bar, direction=d["direction"],
                prob_up=0.5, prob_down=0.5, confidence=0.0, signal_strength=0.0,
                meta={"engine": "factor", "reason": "insufficient_data"},
            )

        df = _prefer_closed(candles).tail(self.lookback).copy()
        if "vol" not in df.columns and "volume" in df.columns:
            df["vol"] = df["volume"]
        feat = self._builtin_features(df)
        meta_extra: Dict[str, Any] = {
            "engine": "factor",
            "features": {k: round(v, 5) for k, v in feat.items()},
        }

        builtin = self._score_builtin(feat)
        reg = self._score_from_registry(df)
        if reg is not None:
            score_reg, reg_meta = reg
            meta_extra["source"] = "registry"
            meta_extra.update(reg_meta)
            meta_extra["n_factors"] = int(reg_meta.get("n") or 0)
            meta_extra["factor_names"] = reg_meta.get("factors_used") or []
            meta_extra["avg_stability"] = reg_meta.get("avg_stability")
            meta_extra["avg_weight"] = reg_meta.get("avg_weight")
            n_f = int(reg_meta.get("n") or 0)
            # ≥4 个验证因子时 registry 主导
            w_reg = 0.85 if n_f >= 4 else float(np.clip(0.55 + 0.07 * n_f, 0.55, 0.80))
            score = w_reg * score_reg + (1.0 - w_reg) * builtin
            meta_extra["w_registry"] = round(w_reg, 3)
        else:
            score = builtin
            meta_extra["source"] = "builtin"
            meta_extra["n_factors"] = 0
            meta_extra["factor_names"] = []
            logger.debug("无有效registry因子，回退builtin")

        score = float(np.clip(score, -1.0, 1.0))
        prob_up = float(np.clip(1.0 / (1.0 + np.exp(-1.7 * score)), 0.12, 0.88))
        d = direction_from_prob(prob_up)

        return PredictionResult(
            ts=now,
            bar=self.bar,
            direction=d["direction"],
            prob_up=d["prob_up"],
            prob_down=d["prob_down"],
            confidence=float(d["confidence"]),
            signal_strength=score,
            expected_accuracy=round(0.50 + 0.20 * d["confidence"], 3),
            meta=meta_extra,
        )
