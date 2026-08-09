"""
因子引擎（优化版）

- 使用已收盘 K 线，降低噪声
- 因子去相关：动量与均值回归分离
- 支持从因子库（计划 C registry）加载启用因子并加权
- 无 registry 时回退到内置稳健组合
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .single_bar import PredictionResult

logger = logging.getLogger("btc_predict.predict.factor_engine")


def _prefer_closed(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if "confirm" in df.columns and len(df) > 1:
        if int(df["confirm"].iloc[-1]) == 0:
            return df.iloc[:-1].copy()
    return df


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=max(3, period // 2)).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=max(3, period // 2)).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


class FactorEngine:
    def __init__(
        self,
        bar: str = "1m",
        lookback: int = 150,
        z_window: int = 40,
        neutral_threshold: float = 0.08,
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
            from btc_predict.factors.registry import FactorRegistry

            reg = FactorRegistry()
            enabled = reg.list_enabled()
            if enabled:
                self._registry_factors = enabled
                logger.info("FactorEngine loaded %d factors from registry", len(enabled))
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

        # 1) 短动量 z（趋势）
        mu = ret.iloc[-window:].mean()
        sigma = float(ret.iloc[-window:].std(ddof=1) or 1e-8)
        ret_z = float((ret.iloc[-1] - mu) / sigma) if pd.notna(ret.iloc[-1]) else 0.0

        # 2) 中期动量（3~8 根），与 ret_z 错开窗口
        mom_med = float(ret.iloc[-8:-1].sum()) if len(ret) >= 9 else float(ret.iloc[-5:].sum())

        # 3) 均值回归信号：价格相对均线偏离（与动量对冲）
        ma = close.rolling(window, min_periods=10).mean()
        ma_dev = float((close.iloc[-1] / ma.iloc[-1] - 1.0) / (sigma * 5 + 1e-8)) if pd.notna(ma.iloc[-1]) else 0.0

        # 4) RSI 偏离（偏均值回归）
        rsi = _rsi(close, 14)
        rsi_last = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0
        rsi_mr = -(rsi_last - 50.0) / 50.0  # 超买 -> 负（看跌回归）

        # 5) 波动压缩/扩张
        vol_short = float(ret.iloc[-max(10, window // 2):].std() or 1e-8)
        vol_long = float(ret.iloc[-window:].std() or 1e-8)
        vol_ratio = vol_short / vol_long

        # 6) 量能变化
        vol_ma = vol.rolling(20, min_periods=5).mean()
        vol_chg = float(vol.iloc[-1] / (vol_ma.iloc[-1] + 1e-12) - 1.0) if pd.notna(vol_ma.iloc[-1]) else 0.0

        # 7) 区间位置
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
        """
        趋势与均值回归显式分离，避免全部同向锁死：
        - 趋势项：ret_z, mom_med
        - 回归项：ma_dev(反转), rsi_mr
        - 调节：vol_ratio 高时降低趋势权重
        """
        trend = 0.35 * np.tanh(feat["ret_z"]) + 0.20 * np.tanh(feat["mom_med"] * 60)
        revert = 0.20 * np.tanh(-feat["ma_dev"]) + 0.15 * np.tanh(feat["rsi_mr"] * 1.2)
        # 高波动时更信回归、少信动量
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
            from btc_predict.factors.atoms import compute_atom_matrix
            from btc_predict.factors.registry import eval_factor_on_df

            scores = []
            weights = []
            names = []
            for item in self._registry_factors:
                val = eval_factor_on_df(item, df)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                w = float(item.get("weight", 1.0))
                # 用历史 IC 符号作为方向，IC 绝对值作权重缩放
                ic = float(item.get("ic", 0.0))
                direction = 1.0 if ic >= 0 else -1.0
                w *= max(0.15, abs(ic) * 8)  # IC 越大权重越高
                scores.append(direction * float(np.tanh(val)))
                weights.append(w)
                names.append(item.get("name", "?"))

            if not scores:
                return None
            warr = np.array(weights)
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
                ts=now,
                bar=self.bar,
                direction="NEUTRAL",
                prob_up=0.5,
                prob_down=0.5,
                confidence=0.0,
                signal_strength=0.0,
                meta={"engine": "factor", "reason": "insufficient_data"},
            )

        df = _prefer_closed(candles).tail(self.lookback).copy()
        feat = self._builtin_features(df)

        meta_extra: Dict[str, Any] = {"engine": "factor", "features": {k: round(v, 5) for k, v in feat.items()}}

        reg = self._score_from_registry(df)
        if reg is not None:
            score, reg_meta = reg
            meta_extra["source"] = "registry"
            meta_extra.update(reg_meta)
            # 与内置轻微混合，避免 registry 冷启动过激
            builtin = self._score_builtin(feat)
            score = 0.7 * score + 0.3 * builtin
        else:
            score = self._score_builtin(feat)
            meta_extra["source"] = "builtin"

        score = float(np.clip(score, -1.0, 1.0))
        prob_up = 1.0 / (1.0 + np.exp(-2.2 * score))
        prob_up = float(np.clip(prob_up, 0.08, 0.92))
        prob_down = 1.0 - prob_up

        edge = abs(prob_up - 0.5)
        if edge < self.neutral_threshold:
            direction = "NEUTRAL"
            confidence = edge / self.neutral_threshold * 0.35
        else:
            direction = "UP" if prob_up > 0.5 else "DOWN"
            confidence = min(1.0, edge / 0.30)

        meta_extra["strength_percentile"] = round(min(1.0, abs(score)), 3)

        return PredictionResult(
            ts=now,
            bar=self.bar,
            direction=direction,
            prob_up=prob_up,
            prob_down=prob_down,
            confidence=float(confidence),
            signal_strength=score,
            expected_accuracy=round(0.50 + 0.22 * confidence, 3),
            meta=meta_extra,
        )
