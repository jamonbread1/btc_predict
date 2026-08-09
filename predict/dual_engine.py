"""双引擎 + Ensemble；5m 图与训练优先读 okx_history/bars.db。"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from data import LiveFetcher
from okx import OKXClient
from util.cache import get_candles_cache
from .factor_engine import FactorEngine
from .stat_engine import StatBucketEngine
from .calibration import ProbabilityCalibrator
from .price_range import estimate_next_bar_range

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
    """Lightweight Charts 需要 UTC Unix 秒。"""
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


def _agreement(dirs: List[str], probs: List[float]) -> Dict[str, Any]:
    avg_prob = sum(probs) / max(len(probs), 1)
    non_neu = [d for d in dirs if d != "NEUTRAL"]
    if len(non_neu) >= 2 and len(set(non_neu)) == 1:
        consensus = non_neu[0]
        strength = abs(avg_prob - 0.5) * 2
        agree = True
    elif non_neu and all(d == non_neu[0] for d in non_neu):
        consensus = non_neu[0]
        strength = abs(avg_prob - 0.5) * 1.2
        agree = len(non_neu) >= 2
    else:
        consensus, strength, agree = "NEUTRAL", abs(probs[0] - probs[-1]) if len(probs) > 1 else 0.0, False
    return {
        "direction": consensus, "agree": agree,
        "avg_prob_up": round(avg_prob, 4),
        "divergence": round(max(probs) - min(probs), 4) if probs else 0.0,
        "strength": round(float(strength), 4),
    }


def _reapply_direction(prob_up: float, neutral_th: float = 0.06) -> Dict[str, Any]:
    edge = abs(prob_up - 0.5)
    if edge < neutral_th:
        direction = "NEUTRAL"
        confidence = edge / neutral_th * 0.4
    else:
        direction = "UP" if prob_up > 0.5 else "DOWN"
        confidence = min(1.0, edge / 0.28)
    return {"direction": direction, "prob_up": prob_up, "prob_down": 1.0 - prob_up, "confidence": float(confidence)}


class DualEngineService:
    def __init__(self) -> None:
        self.client = OKXClient()
        self.fetcher = LiveFetcher(
            inst_id="BTC-USDT", swap_inst_id="BTC-USDT-SWAP",
            client=self.client, candle_ttl=10.0,
        )
        self.factor = FactorEngine(bar="1m", lookback=300, use_registry=True)
        self.stat = StatBucketEngine(bar="1m", lookback=800, n_bins=5, min_bin_count=20)
        self.calibrator = ProbabilityCalibrator()
        self.ensemble = None
        self._reload_ensemble()
        self._cache_5m: Optional[List[Dict[str, Any]]] = None
        self._cache_5m_ts: float = 0.0
        self._cache_5m_ttl: float = 30.0
        self._last_calib_mono: float = 0.0
        self._calib_interval: float = 300.0
        self._hist_source: str = "none"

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

    def _maybe_recalibrate(self, candles: pd.DataFrame) -> None:
        now = time.monotonic()
        if now - self._last_calib_mono < self._calib_interval:
            return
        self._last_calib_mono = now

        def score_fn(sub: pd.DataFrame) -> float:
            return self.factor.predict(sub).prob_up

        try:
            info = self.calibrator.fit_from_candles_and_engine(candles, score_fn, lookback=220)
            logger.info("recalibrated %s", info)
        except Exception as e:
            logger.warning("recalibrate failed: %s", e)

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

    def _build_klines_5m(self, candles_1m: pd.DataFrame, hist_limit: int = 240) -> Dict[str, Any]:
        """优先 okx_history 5m，失败再走 OKX REST。"""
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
                # 1) 本地库
                local = self._load_local_5m(hist_limit)
                if local is not None and not local.empty:
                    hist_bars = _df_to_tv_bars(local)
                    source = "okx_history"
                    logger.info("5m chart from okx_history n=%d last=%s",
                                len(hist_bars), hist_bars[-1]["time"] if hist_bars else None)
                else:
                    # 2) API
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
            elif bars and bars[-1]["time"] > live_bar["time"]:
                # 本地库若超前/错乱，不覆盖，仅附加
                pass

        first_t = bars[0]["time"] if bars else None
        last_t = bars[-1]["time"] if bars else None
        return {
            "bars": bars,
            "live": live_bar,
            "interval": "5m",
            "source": source,
            "n": len(bars),
            "time_first_utc": datetime.fromtimestamp(first_t, tz=timezone.utc).isoformat() if first_t else None,
            "time_last_utc": datetime.fromtimestamp(last_t, tz=timezone.utc).isoformat() if last_t else None,
        }

    def run(self, period: str = "15m", include_taker: bool = False) -> Dict[str, Any]:
        period = period if period in PERIOD_MINUTES else "15m"
        snap = self.fetcher.fetch(candle_limit=300, include_taker=include_taker)
        candles = snap.candles_1m
        self._maybe_recalibrate(candles)

        factor_pred = self.factor.predict(candles)
        stat_pred = self.stat.predict(candles)

        f_cal = self.calibrator.apply(factor_pred.prob_up)
        s_cal = self.calibrator.apply(stat_pred.prob_up)
        f_adj = _reapply_direction(f_cal)
        s_adj = _reapply_direction(s_cal)

        factor_dict = factor_pred.to_dict()
        factor_dict.update(f_adj)
        factor_dict["prob_up_raw"] = factor_pred.prob_up
        factor_dict["calibrated"] = True

        stat_dict = stat_pred.to_dict()
        stat_dict.update(s_adj)
        stat_dict["prob_up_raw"] = stat_pred.prob_up
        stat_dict["calibrated"] = True

        ens_dict: Dict[str, Any] = {
            "ready": False, "direction": "NEUTRAL",
            "prob_up": 0.5, "prob_down": 0.5, "confidence": 0.0,
        }
        dirs = [f_adj["direction"], s_adj["direction"]]
        probs = [f_adj["prob_up"], s_adj["prob_up"]]
        if self.ensemble and self.ensemble.is_ready():
            p_ens, ens_meta = self.ensemble.predict_proba_up(candles)
            p_ens_cal = self.calibrator.apply(p_ens)
            e_adj = _reapply_direction(p_ens_cal)
            ens_dict = {
                **e_adj, "prob_up_raw": p_ens, "ready": True,
                "meta": ens_meta, "train_meta": self.ensemble.meta.get("ensemble"),
            }
            dirs.append(e_adj["direction"])
            probs.append(e_adj["prob_up"])

        state = self._period_state(candles, period)
        klines = self._build_klines_5m(candles, hist_limit=300)
        consensus = _agreement(dirs, probs)
        avg_p = consensus["avg_prob_up"]
        avg_conf = sum(x.get("confidence", 0) for x in (f_adj, s_adj, ens_dict)) / (3 if ens_dict.get("ready") else 2)
        next_range = estimate_next_bar_range(candles, prob_up=avg_p, confidence=avg_conf, bar="1m")

        try:
            from data.history_store import db_status
            hist = db_status()
        except Exception:
            hist = {"found": False}

        payload = {
            "ok": True,
            "period": period,
            "state": state,
            "factor": factor_dict,
            "stat": stat_dict,
            "ensemble": ens_dict,
            "consensus": consensus,
            "next_bar": next_range,
            "calibration": {
                "temperature": round(self.calibrator.temperature, 4),
                "bias": round(self.calibrator.bias, 4),
                "mix": getattr(self.calibrator, "mix", 0.55),
            },
            "klines_5m": klines,
            "history_db": hist,
            "bin_sample_count": self.stat.last_bin_count,
            "candles_n": len(candles),
            "candles_from_cache": snap.from_cache,
        }
        audit.info(
            "period=%s consensus=%s p_up=%.3f ens=%s n=%d chart=%s",
            period, consensus["direction"], avg_p, ens_dict.get("ready"),
            len(candles), klines.get("source"),
        )
        return payload
