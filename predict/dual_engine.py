"""双引擎 + Ensemble + 宏观 + 可训练权重。

系统化对齐（方案 A）：
- 预测目标：下一根**已收盘** 5m 的 close[t+1] > close[t]
- 主特征序列：本地/API **5m 已收盘 K 线**（与训练、回测同频）
- 1m 仅用于 UI 周期状态与当前 5m 合成展示
- pred_log 结算与回测同一标签定义
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from data import LiveFetcher
from okx import OKXClient
from util.cache import get_candles_cache
from .factor_engine import FactorEngine
from .stat_engine import StatBucketEngine
from .calibration import ProbabilityCalibrator
from .price_range import estimate_next_bar_range
from .direction import direction_from_prob

logger = logging.getLogger("predict.dual_engine")
audit = logging.getLogger("btc_predict.audit")

PERIOD_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}


def _candles_raw_to_df(raw: List[List[str]]) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "vol", "confirm"])
    rows = []
    for r in raw:
        rows.append({
            "ts": pd.to_datetime(int(r[0]), unit="ms", utc=True),
            "open": float(r[1]), "high": float(r[2]), "low": float(r[3]),
            "close": float(r[4]), "vol": float(r[5]),
            "confirm": int(r[8]) if len(r) > 8 else 0,
        })
    return pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)


def _df_to_tv_bars(df: pd.DataFrame) -> List[Dict[str, Any]]:
    out = []
    for _, row in df.iterrows():
        ts = row["ts"]
        if hasattr(ts, "timestamp"):
            t = int(pd.Timestamp(ts).tz_convert("UTC").timestamp()) if getattr(ts, "tzinfo", None) else int(pd.Timestamp(ts, tz="UTC").timestamp())
        else:
            t = int(pd.Timestamp(ts, tz="UTC").timestamp())
        out.append({
            "time": t,
            "open": round(float(row["open"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
            "close": round(float(row["close"]), 2),
        })
    return out


def _ensure_vol(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "vol" not in out.columns and "volume" in out.columns:
        out["vol"] = out["volume"]
    if "volume" not in out.columns and "vol" in out.columns:
        out["volume"] = out["vol"]
    if "confirm" not in out.columns:
        out["confirm"] = 1
    return out


def _drop_forming_5m(df: pd.DataFrame) -> pd.DataFrame:
    """去掉未收盘的最后一根 5m（confirm=0 或时间尚未走完）。"""
    if df is None or df.empty:
        return df
    out = _ensure_vol(df)
    if "confirm" in out.columns and len(out) > 1:
        try:
            if int(out["confirm"].iloc[-1]) == 0:
                out = out.iloc[:-1].copy()
        except Exception:
            pass
    if out.empty:
        return out
    try:
        last_ts = pd.Timestamp(out["ts"].iloc[-1])
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize("UTC")
        age = (datetime.now(timezone.utc) - last_ts.to_pydatetime()).total_seconds()
        # 5m 未走满则视为 forming
        if age < 295 and len(out) > 1:
            out = out.iloc[:-1].copy()
    except Exception:
        pass
    return out.reset_index(drop=True)


def _synthesize_current_5m(candles_1m: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if candles_1m is None or candles_1m.empty:
        return None
    now = datetime.now(timezone.utc)
    epoch = int(now.timestamp())
    period_start_ts = epoch - (epoch % 300)
    period_start = datetime.fromtimestamp(period_start_ts, tz=timezone.utc)
    ts_col = candles_1m["ts"]
    if not pd.api.types.is_datetime64_any_dtype(ts_col):
        ts_col = pd.to_datetime(ts_col, utc=True)
    mask = ts_col >= period_start
    chunk = candles_1m.loc[mask]
    if chunk.empty:
        last = candles_1m.iloc[-1]
        return {
            "time": period_start_ts,
            "open": round(float(last["open"]), 2),
            "high": round(float(last["high"]), 2),
            "low": round(float(last["low"]), 2),
            "close": round(float(last["close"]), 2),
            "forming": True,
        }
    return {
        "time": period_start_ts,
        "open": round(float(chunk["open"].iloc[0]), 2),
        "high": round(float(chunk["high"].max()), 2),
        "low": round(float(chunk["low"].min()), 2),
        "close": round(float(chunk["close"].iloc[-1]), 2),
        "forming": True,
    }


class DualEngineService:
    def __init__(self) -> None:
        self.client = OKXClient()
        self.fetcher = LiveFetcher(
            inst_id="BTC-USDT",
            swap_inst_id="BTC-USDT-SWAP",
            client=self.client,
            candle_ttl=10.0,
            hist_limit=2000,
        )
        # 与回测/训练统一：5m
        self.factor = FactorEngine(bar="5m", lookback=400, use_registry=True, neutral_threshold=0.0)
        self.stat = StatBucketEngine(
            bar="5m", lookback=1500, n_bins=4, min_bin_count=25, laplace_alpha=1.0
        )
        self.calibrator = ProbabilityCalibrator()
        self.ensemble = None
        self._reload_ensemble()
        try:
            from models.weights import WeightStore
            self.weights = WeightStore()
        except Exception:
            self.weights = None
        self._cache_5m: Optional[List[Dict[str, Any]]] = None
        self._cache_5m_ts: float = 0.0
        self._cache_5m_ttl: float = 30.0
        self._last_calib_mono: float = 0.0
        self._calib_interval: float = 600.0
        self._calib_lock = threading.Lock()
        self._calib_running = False
        self._boot_mono = time.monotonic()
        self._macro_cache: Optional[Dict[str, Any]] = None
        self._macro_cache_ts: float = 0.0
        self._hist_source: str = "none"
        self._last_logged_bar: Optional[int] = None
        self._predict_bar = "5m"

    def _reload_ensemble(self) -> None:
        try:
            from models.ensemble import EnsembleModel
            self.ensemble = EnsembleModel.load()
            if self.ensemble.is_ready():
                logger.info("ensemble loaded members=%s", list(self.ensemble.models.keys()))
        except Exception as e:
            logger.debug("ensemble not ready: %s", e)
            self.ensemble = None

    def reload_models(self) -> None:
        self.factor.reload_registry()
        self._reload_ensemble()
        try:
            from models.weights import WeightStore
            self.weights = WeightStore()
        except Exception:
            pass

    def _maybe_recalibrate_async(self, candles: pd.DataFrame) -> None:
        if time.monotonic() - self._boot_mono < 90.0:
            return
        if time.monotonic() - self._last_calib_mono < self._calib_interval:
            return
        if self._calib_running:
            return

        def _job() -> None:
            with self._calib_lock:
                if self._calib_running:
                    return
                self._calib_running = True
            try:
                self._last_calib_mono = time.monotonic()

                def score_fn(sub: pd.DataFrame) -> float:
                    return self.factor.predict(sub).prob_up

                tail = candles.tail(220) if candles is not None else candles
                info = self.calibrator.fit_from_candles_and_engine(tail, score_fn, lookback=160)
                logger.info("recalibrated(async) %s", info)
            except Exception as e:
                logger.warning("recalibrate failed: %s", e)
            finally:
                self._calib_running = False

        threading.Thread(target=_job, name="calib-bg", daemon=True).start()

    def _period_state(self, candles_1m: pd.DataFrame, period: str) -> Dict[str, Any]:
        minutes = PERIOD_MINUTES.get(period, 15)
        now = datetime.now(timezone.utc)
        if candles_1m is None or candles_1m.empty:
            return {
                "period": period, "period_open": None, "last_price": None,
                "period_return_pct": None, "remaining_sec": None, "offset_min": None,
            }
        last_price = float(candles_1m["close"].iloc[-1])
        epoch = int(now.timestamp())
        period_start_ts = epoch - (epoch % (minutes * 60))
        remaining = minutes * 60 - (epoch - period_start_ts)
        period_start = datetime.fromtimestamp(period_start_ts, tz=timezone.utc)
        ts_col = candles_1m["ts"]
        if not pd.api.types.is_datetime64_any_dtype(ts_col):
            ts_col = pd.to_datetime(ts_col, utc=True)
        mask = ts_col >= period_start
        period_open = float(candles_1m.loc[mask, "open"].iloc[0]) if mask.any() else float(candles_1m["open"].iloc[-1])
        ret_pct = (last_price / period_open - 1.0) * 100.0 if period_open else 0.0
        return {
            "period": period,
            "period_open": round(period_open, 2),
            "last_price": round(last_price, 2),
            "period_return_pct": round(ret_pct, 4),
            "remaining_sec": int(remaining),
            "offset_min": int((epoch - period_start_ts) // 60),
            "server_time_utc": now.isoformat(),
        }

    def _load_local_5m(self, hist_limit: int) -> Optional[pd.DataFrame]:
        try:
            from data.history_store import load_ohlcv
            df = load_ohlcv(symbol="BTC-USDT-SWAP", bar="5m", limit=hist_limit)
            if df is not None and len(df) >= 10:
                return df
        except Exception as e:
            logger.warning("local 5m load failed: %s", e)
        return None

    def _load_closed_5m_for_predict(self, hist_limit: int = 2000) -> Tuple[pd.DataFrame, str]:
        """预测主序列：已收盘 5m，与 bars.db / 回测对齐。"""
        local = self._load_local_5m(hist_limit)
        if local is not None and len(local) >= 80:
            closed = _drop_forming_5m(local)
            if len(closed) >= 80:
                return closed, "okx_history:5m"

        try:
            raw_5m = self.client.get_candles(inst_id="BTC-USDT", bar="5m", limit=min(hist_limit, 300))
            df_5m = _candles_raw_to_df(raw_5m)
            if "confirm" in df_5m.columns and df_5m["confirm"].notna().any():
                closed = df_5m[df_5m["confirm"] == 1]
                if closed.empty:
                    closed = df_5m.iloc[:-1] if len(df_5m) > 1 else df_5m
            else:
                closed = df_5m.iloc[:-1] if len(df_5m) > 1 else df_5m
            closed = _ensure_vol(closed).reset_index(drop=True)
            if len(closed) >= 60:
                return closed, "okx_api:5m"
        except Exception as e:
            logger.warning("api 5m failed: %s", e)

        if local is not None and not local.empty:
            return _ensure_vol(local).reset_index(drop=True), "okx_history:5m_raw"
        return pd.DataFrame(), "none"

    def _get_macro(self, candles: pd.DataFrame) -> Dict[str, Any]:
        now = time.monotonic()
        if self._macro_cache and (now - self._macro_cache_ts) < 60.0:
            return self._macro_cache
        try:
            from data.macro_signals import collect_macro_bundle
            bundle = collect_macro_bundle(candles)
        except Exception as e:
            logger.warning("macro bundle failed: %s", e)
            bundle = {"ok": False, "composite_score": 0.0, "error": str(e)}
        self._macro_cache = bundle
        self._macro_cache_ts = now
        return bundle

    def _get_bias(self) -> Dict[str, Any]:
        try:
            from data.pred_log import compute_bias
            # 与回测一致：优先 live；不足时用同版本 backtest 填充
            return compute_bias(min_n=40, use_backtest_fill=True)
        except Exception as e:
            return {"ok": False, "bias": 0.0, "error": str(e)}

    def _log_and_settle(self, consensus: Dict[str, Any], df_5m_closed: pd.DataFrame) -> None:
        """记录对「下一根 5m」的预测；结算已收盘目标棒（close 相对前收）。"""
        try:
            from data.pred_log import record_prediction, settle_bar

            if df_5m_closed is None or len(df_5m_closed) < 2:
                return

            last_ts = int(pd.Timestamp(df_5m_closed["ts"].iloc[-1]).timestamp())
            # 预测目标：下一根起点 = 最后已收盘棒 + 300s
            target_ts = last_ts + 300
            if self._last_logged_bar != target_ts:
                record_prediction(
                    bar_ts=target_ts,
                    prob_up=float(consensus["prob_up"]),
                    direction=str(consensus["direction"]),
                    actual_up=None,
                    period="5m",
                    source="live",
                    meta={
                        "agree": consensus.get("agree"),
                        "label": "next_close_gt_prev_close",
                        "feature_bar_ts": last_ts,
                    },
                )
                self._last_logged_bar = target_ts

            # 结算：最后已收盘棒 T 的方向 = close[T] > close[T-1]
            cur_close = float(df_5m_closed["close"].iloc[-1])
            prev_close = float(df_5m_closed["close"].iloc[-2])
            actual_up = 1 if cur_close > prev_close else 0
            settle_bar(last_ts, actual_up, period="5m", source="live")
        except Exception as e:
            logger.debug("pred_log skip: %s", e)

    def _build_klines_5m(self, candles_1m: pd.DataFrame, hist_limit: int = 240) -> Dict[str, Any]:
        now_mono = time.monotonic()
        hist_bars: List[Dict[str, Any]] = []
        source = "none"
        ckey = f"5m:local+api:{hist_limit}"
        cc = get_candles_cache()

        if self._cache_5m and (now_mono - self._cache_5m_ts) < self._cache_5m_ttl:
            hist_bars = list(self._cache_5m)
            source = self._hist_source
        else:
            cached = cc.get(ckey)
            if cached is not None:
                hist_bars = list(cached.get("bars") or [])
                source = cached.get("source", "cache")
                self._cache_5m, self._cache_5m_ts = hist_bars, now_mono
                self._hist_source = source
            else:
                local = self._load_local_5m(hist_limit)
                if local is not None and not local.empty:
                    hist_bars = _df_to_tv_bars(local)
                    source = "okx_history"
                else:
                    try:
                        raw_5m = self.client.get_candles(inst_id="BTC-USDT", bar="5m", limit=min(hist_limit, 300))
                        df_5m = _candles_raw_to_df(raw_5m)
                        if "confirm" in df_5m.columns and df_5m["confirm"].notna().any():
                            closed = df_5m[df_5m["confirm"] == 1]
                            if closed.empty:
                                closed = df_5m.iloc[:-1] if len(df_5m) > 1 else df_5m
                        else:
                            closed = df_5m.iloc[:-1] if len(df_5m) > 1 else df_5m
                        hist_bars = _df_to_tv_bars(closed)
                        source = "okx_api"
                    except Exception as e:
                        logger.warning("官方 5m 失败: %s", e)
                        if self._cache_5m:
                            hist_bars = list(self._cache_5m)
                            source = "stale_cache"
                self._cache_5m = hist_bars
                self._cache_5m_ts = now_mono
                self._hist_source = source
                cc.set(ckey, {"bars": hist_bars, "source": source}, ttl=self._cache_5m_ttl)

        live_bar = _synthesize_current_5m(candles_1m)
        bars = list(hist_bars)
        if live_bar is not None:
            clean = {k: v for k, v in live_bar.items() if k != "forming"}
            if bars and bars[-1]["time"] == live_bar["time"]:
                bars[-1] = clean
            elif not bars or bars[-1]["time"] < live_bar["time"]:
                bars.append(clean)

        first_t = bars[0]["time"] if bars else None
        last_t = bars[-1]["time"] if bars else None
        return {
            "bars": bars, "live": live_bar, "interval": "5m", "source": source, "n": len(bars),
            "time_first_utc": datetime.fromtimestamp(first_t, tz=timezone.utc).isoformat() if first_t else None,
            "time_last_utc": datetime.fromtimestamp(last_t, tz=timezone.utc).isoformat() if last_t else None,
        }

    def invalidate_5m_cache(self) -> None:
        self._cache_5m = None
        self._cache_5m_ts = 0.0

    def run(self, period: str = "5m", include_taker: bool = False) -> Dict[str, Any]:
        t0 = time.monotonic()
        period = period if period in PERIOD_MINUTES else "5m"

        # 1m：仅 UI / 宏观辅助 / 图表 live 棒
        snap = self.fetcher.fetch(candle_limit=300, include_taker=include_taker, merge_history=True)
        candles_1m = snap.candles_1m

        # 5m 已收盘：引擎主输入（与训练、回测对齐）
        df_5m, src_5m = self._load_closed_5m_for_predict(hist_limit=2000)
        if df_5m is None or len(df_5m) < 80:
            # 极端兜底：用 1m（会在 payload 标明 mismatch）
            predict_df = _ensure_vol(candles_1m) if candles_1m is not None else pd.DataFrame()
            predict_source = "fallback_1m"
            logger.warning("5m closed bars insufficient; fallback 1m n=%d", len(predict_df))
        else:
            predict_df = df_5m
            predict_source = src_5m

        factor_pred = self.factor.predict(predict_df)
        stat_pred = self.stat.predict(predict_df)

        f_cal = self.calibrator.apply(factor_pred.prob_up)
        s_cal = self.calibrator.apply(stat_pred.prob_up)
        f_adj = direction_from_prob(f_cal)
        s_adj = direction_from_prob(s_cal)

        factor_dict = factor_pred.to_dict()
        factor_dict.update(f_adj)
        factor_dict["prob_up_raw"] = factor_pred.prob_up
        factor_dict["calibrated"] = True

        stat_dict = stat_pred.to_dict()
        stat_dict.update(s_adj)
        stat_dict["prob_up_raw"] = stat_pred.prob_up
        stat_dict["calibrated"] = True

        ens_dict: Dict[str, Any] = {
            "ready": False, "direction": "UP",
            "prob_up": 0.5, "prob_down": 0.5, "confidence": 0.0,
        }
        p_ens_cal = None
        if self.ensemble and self.ensemble.is_ready():
            p_ens, ens_meta = self.ensemble.predict_proba_up(predict_df)
            if hasattr(self.calibrator, "apply_light"):
                p_ens_cal = self.calibrator.apply_light(p_ens)
            else:
                p_ens_cal = self.calibrator.apply(p_ens)
            e_adj = direction_from_prob(p_ens_cal)
            ens_dict = {
                **e_adj, "prob_up_raw": p_ens, "ready": True,
                "meta": ens_meta, "train_meta": self.ensemble.meta.get("ensemble"),
            }

        # 宏观仍可用 1m 尾部（资金费等与频率无关）
        macro_bundle = self._get_macro(candles_1m if candles_1m is not None and len(candles_1m) else predict_df)
        if self.weights:
            macro_score = self.weights.macro_score_from_bundle(macro_bundle)
        else:
            macro_score = float(macro_bundle.get("composite_score") or 0)

        if self.weights:
            blended, used_w = self.weights.blend_probs(
                f_adj["prob_up"], s_adj["prob_up"], p_ens_cal, macro_score
            )
        else:
            if p_ens_cal is not None:
                used_w = {"factor": 0.35, "stat": 0.30, "ensemble": 0.25, "macro": 0.10}
                blended = (
                    0.35 * f_adj["prob_up"] + 0.30 * s_adj["prob_up"]
                    + 0.25 * p_ens_cal + 0.10 * (0.5 + 0.5 * macro_score)
                )
            else:
                used_w = {"factor": 0.45, "stat": 0.45, "ensemble": 0.0, "macro": 0.10}
                blended = 0.45 * f_adj["prob_up"] + 0.45 * s_adj["prob_up"] + 0.10 * (0.5 + 0.5 * macro_score)

        bias_info = self._get_bias()
        bias = float(bias_info.get("bias") or 0.0)
        try:
            from data.pred_log import apply_bias
            blended = apply_bias(blended, bias)
        except Exception:
            blended = float(min(0.95, max(0.05, blended - bias)))

        consensus_adj = direction_from_prob(blended)
        consensus = {
            **consensus_adj,
            "avg_prob_up": round(blended, 4),
            "agree": True,
            "weights_used": used_w,
            "macro_score": round(macro_score, 4),
            "bias_applied": round(bias, 5),
            "label": "next_5m_close_gt_prev_close",
            "predict_source": predict_source,
            "predict_n": int(len(predict_df)),
        }

        if predict_source.startswith("okx") and len(predict_df) >= 2:
            self._log_and_settle(consensus, predict_df)

        state = self._period_state(candles_1m, period)
        klines = self._build_klines_5m(candles_1m, hist_limit=300)
        next_range = estimate_next_bar_range(
            predict_df if len(predict_df) else candles_1m,
            prob_up=blended,
            confidence=consensus_adj["confidence"],
            bar="5m",
        )

        try:
            from data.history_store import db_status
            hist = db_status()
        except Exception:
            hist = {"found": False}

        try:
            self._maybe_recalibrate_async(predict_df)
        except Exception:
            pass

        elapsed = round(time.monotonic() - t0, 3)
        payload = {
            "ok": True,
            "period": period,
            "horizon": "next_5m_bar",
            "label": "close[t+1] > close[t]",
            "state": state,
            "factor": factor_dict,
            "stat": stat_dict,
            "ensemble": ens_dict,
            "macro": macro_bundle,
            "consensus": consensus,
            "pred_bias": bias_info,
            "weights": self.weights.get() if self.weights else {},
            "next_bar": next_range,
            "calibration": {
                "temperature": round(self.calibrator.temperature, 4),
                "bias": round(self.calibrator.bias, 4),
                "mix": round(getattr(self.calibrator, "mix", 0.35), 3),
            },
            "klines_5m": klines,
            "history_db": hist,
            "bin_sample_count": self.stat.last_bin_count,
            "candles_n": len(candles_1m) if candles_1m is not None else 0,
            "predict_bars_n": int(len(predict_df)),
            "predict_source": predict_source,
            "candles_extra": snap.extra,
            "candles_from_cache": snap.from_cache,
            "elapsed_sec": elapsed,
        }
        audit.info(
            "period=%s dir=%s p=%.3f bias=%.4f src=%s n5m=%d elapsed=%.2fs",
            period, consensus["direction"], blended, bias, predict_source, len(predict_df), elapsed,
        )
        return payload
