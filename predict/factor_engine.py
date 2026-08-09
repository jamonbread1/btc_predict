"""因子引擎：registry 用 OOS 符号与质量权重，值先滚动标准化。"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .single_bar import PredictionResult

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
    """取最近值的滚动 z-score，抑制量纲差异。"""
    if s is None or len(s) < 10:
        return 0.0
    tail = s.tail(window).astype(float)
    mu = float(tail.mean())
    sd = float(tail.std(ddof=1) or 0.0)
    last = float(tail.iloc[-1]) if pd.notna(tail.iloc[-1]) else mu
    if not np.isfinite(sd) or sd < 1e-12:
        return 0.0
    return float(np.clip((last - mu) / sd, -4.0, 4.0))


class FactorEngine:
    def __init__(
        self,
        bar: str = "1m",
        lookback: int = 400,
        z_window: int = 40,
        neutral_threshold: float = 0.06,
        use_registry: bool = True,
    ) -> None:
        self.bar = bar
        self.lookback = lookback
        self.z_window = z_window
        self.neutral_threshold = neutral_threshold
        self.use_registry = use_registry
        self._registry_factors: Optional[List[Dict[str, Any]]] = None
        if use_registry:
            self._try_load_registry()

    def _try_load_registry(self) -> None:
        try:
            from factors.registry import FactorRegistry

            enabled = FactorRegistry().list_enabled()
            enabled = sorted(
                enabled,
                key=lambda x: float(x.get("quality") or abs(x.get("oos_rank_ic") or 0)),
                reverse=True,
            )[:12]
            self._registry_factors = enabled or None
            if enabled:
                logger.info("FactorEngine loaded %d factors", len(enabled))
        except Exception as e:
            logger.debug("registry not ready: %s", e)
            self._registry_factors = None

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

            scores, weights, names = [], [], []
            for item in self._registry_factors:
                try:
                    # 优先整列，再取滚动 z；回退到单点 eval
                    series = None
                    try:
                        series = eval_factor_series(item, df)
                    except Exception:
                        series = None

                    if series is not None and len(series.dropna()) >= 15:
                        z_val = _series_z_last(series, window=80)
                    else:
                        from factors.registry import eval_factor_on_df

                        raw = eval_factor_on_df(item, df)
                        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                            continue
                        z_val = float(np.clip(float(raw), -3.0, 3.0))

                    signed = float(
                        item.get("oos_rank_ic") or item.get("rank_ic") or item.get("ic") or 0
                    )
                    direction = 1.0 if signed >= 0 else -1.0
                    w = float(item.get("weight") or 1.0)
                    st = float(item.get("stability") or 0.5)
                    q = float(item.get("quality") or abs(signed))
                    w = w * (0.5 + 0.5 * st) * (0.6 + 4.0 * min(q, 0.1))
                    scores.append(direction * float(np.tanh(0.75 * z_val)))
                    weights.append(max(0.05, w))
                    names.append(item.get("name", "?"))
                except Exception:
                    continue

            if not scores:
                return None
            warr = np.asarray(weights, dtype=float)
            warr = warr / (warr.sum() + 1e-12)
            score = float(np.clip(np.dot(warr, scores), -1.0, 1.0))
            return score, {"factors_used": names, "n": len(names)}
        except Exception as e:
            logger.warning("registry score failed: %s", e)
            return None

    def predict(self, candles: pd.DataFrame) -> PredictionResult:
        now = datetime.now(timezone.utc)
        if candles is None or len(candles) < 50:
            return PredictionResult(
                ts=now, bar=self.bar, direction="NEUTRAL",
                prob_up=0.5, prob_down=0.5, confidence=0.0, signal_strength=0.0,
                meta={"engine": "factor", "reason": "insufficient_data"},
            )

        df = _prefer_closed(candles).tail(self.lookback).copy()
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
            n_f = int(reg_meta.get("n") or 0)
            # 因子越多，registry 权重越高；至少 0.55，最多 0.80
            w_reg = float(np.clip(0.50 + 0.03 * n_f, 0.55, 0.80))
            score = w_reg * score_reg + (1.0 - w_reg) * builtin
            meta_extra["w_registry"] = round(w_reg, 3)
        else:
            score = builtin
            meta_extra["source"] = "builtin"

        score = float(np.clip(score, -1.0, 1.0))
        prob_up = float(np.clip(1.0 / (1.0 + np.exp(-1.7 * score)), 0.12, 0.88))
        edge = abs(prob_up - 0.5)
        if edge < self.neutral_threshold:
            direction = "NEUTRAL"
            confidence = edge / self.neutral_threshold * 0.45
        else:
            direction = "UP" if prob_up > 0.5 else "DOWN"
            confidence = min(1.0, edge / 0.26)

        return PredictionResult(
            ts=now,
            bar=self.bar,
            direction=direction,
            prob_up=prob_up,
            prob_down=1.0 - prob_up,
            confidence=float(confidence),
            signal_strength=score,
            expected_accuracy=round(0.50 + 0.20 * confidence, 3),
            meta=meta_extra,
        )
