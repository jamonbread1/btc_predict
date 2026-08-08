"""盘中实时信号：当前 5m 周期未完结时，动态计算方向/概率/强度，供前端高频轮询。

思路（参考 bocaiji.cc 的交互语义）：
- 统计量锚定"周期 open"：cur_ret = 现价/本周期open - 1，随周期推进从 0 长到完整单根收益；
  z = (cur_ret - μ_ret1) / σ_ret1（μ/σ 用已完结 K 线滚动窗口），周期性天然自归一
- 盘中概率是"用不完整信息给出的条件概率"，预期准确率以收盘后结算口径为准，
  数值会随周期临近收盘逐渐收敛到引擎的正式预测——这是正确行为而非抖动
"""
import threading
import time
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

log = get_logger("pipeline.live_signal")

BAR_SECONDS = 300          # 5m 周期
_CACHE_TTL = 5.0           # 秒级缓存，避免拖拽式轮询压垮特征构建
_cache: Dict[str, Any] = {"exp": 0.0, "payload": None}
_lock = threading.Lock()


def _stat_live(df_tail: pd.DataFrame, period_open: float, current: float) -> Optional[Dict[str, Any]]:
    try:
        from src.config import get_config
        from src.models.stat_engine import StatBucketEngine
        eng = StatBucketEngine.load_cached(config=get_config())
        if eng is None or not getattr(eng, "fitted_", False):
            return None
        close = df_tail["close"].astype(float)
        # μ/σ 只用已完结 K 线（剔除最后一根未完结）
        ret1 = close.iloc[:-1].pct_change().dropna()
        if len(ret1) < eng.z_window:
            return None
        win = ret1.tail(eng.z_window)
        mu, sd = float(win.mean()), float(win.std())
        if not np.isfinite(sd) or sd <= 1e-12:
            return None
        cur_ret = current / (period_open + 1e-12) - 1.0
        z = (cur_ret - mu) / sd
        b = int(np.searchsorted(np.asarray(eng.edges_, dtype=float), z, side="right"))
        b = int(min(max(b, 0), len(eng.bucket_probs_) - 1))
        prob = float(eng.bucket_probs_[b])
        strength = float(np.interp(abs(z), eng.abs_z_pct_v, eng.abs_z_pct_x)) \
            if eng.abs_z_pct_v else 0.0
        return {
            "z": round(float(z), 4),
            "prob_up": round(prob, 4),
            "prob_down": round(1.0 - prob, 4),
            "direction": "UP" if prob >= 0.5 else "DOWN",
            "bucket": b,
            "bucket_n": int(eng.bucket_counts_[b]) if b < len(eng.bucket_counts_) else 0,
            "strength_pct": round(strength, 2),
        }
    except Exception as e:
        log.debug("stat live soft-fail: %s", e)
        return None


def _lgbm_live(df_tail: pd.DataFrame) -> Optional[Dict[str, Any]]:
    try:
        from src.config import get_config
        from src.models.offset_engine import OffsetFactorEngine
        eng, _meta = OffsetFactorEngine.load_cached(get_config())
        if eng is None or eng.model is None:
            return None
        from src.core import services
        pipe = services.get_future_predictor().feature_pipeline
        with services.feature_build_lock():
            df_feats = pipe.build_dataset(df_tail.tail(400).copy(), drop_target_nan=False)
        if df_feats is None or df_feats.empty:
            return None
        out = eng.predict_one(df_feats)
        if out is None:
            return None
        return {
            "prob_up": out.get("prob_up"),
            "prob_down": out.get("prob_down"),
            "direction": out.get("direction"),
            "pred_ret": out.get("pred_ret"),
            "strength_pct": out.get("strength_pct", 0.0),
        }
    except Exception as e:
        log.debug("lgbm live soft-fail: %s", e)
        return None


def compute_live_signal(df_tail: Optional[pd.DataFrame], bar_seconds: int = BAR_SECONDS) -> Dict[str, Any]:
    """输入最近若干根 K 线（最后一根允许未完结），输出盘中实时信号快照。"""
    now = time.time()
    with _lock:
        if _cache["payload"] is not None and now < _cache["exp"]:
            return _cache["payload"]

    if df_tail is None or len(df_tail) < 60:
        payload = {"ok": False, "note": "数据不足"}
    else:
        last = df_tail.iloc[-1]
        bar_start = int(pd.to_datetime(last["timestamp"]).timestamp())
        period_open = float(last["open"])
        current = float(last["close"])
        elapsed = int(max(0, now - bar_start))
        closed = elapsed >= bar_seconds
        cur_ret_pct = (current / (period_open + 1e-12) - 1.0) * 100.0
        payload = {
            "ok": True,
            "bar_start": bar_start,
            "bar_open": round(period_open, 2),
            "current": round(current, 2),
            "cur_ret_pct": round(cur_ret_pct, 4),
            "elapsed_s": min(elapsed, bar_seconds),
            "remain_s": max(0, bar_seconds - elapsed),
            "bar_closed": closed,
            "stat": _stat_live(df_tail, period_open, current),
            "lgbm": _lgbm_live(df_tail),
        }

    with _lock:
        _cache["payload"] = payload
        _cache["exp"] = now + _CACHE_TTL
    return payload
