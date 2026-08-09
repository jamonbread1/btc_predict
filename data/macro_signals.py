"""宏观/情绪特征：成交量、动量、多空比、市值代理、Polymarket 多主题。"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger("data.macro_signals")

BTC_CIRCULATING_APPROX = 19_800_000.0


def _okx_get(path: str, params: Dict[str, Any], timeout: float = 10.0) -> Any:
    from okx.endpoints import BASE_URLS

    last = None
    for base in BASE_URLS:
        try:
            r = requests.get(
                f"{base}{path}",
                params=params,
                timeout=timeout,
                headers={"User-Agent": "btc_predict/0.9"},
            )
            if r.status_code != 200:
                last = RuntimeError(f"HTTP {r.status_code}")
                continue
            body = r.json()
            if str(body.get("code", "0")) != "0":
                last = RuntimeError(body.get("msg"))
                continue
            return body.get("data")
        except Exception as e:
            last = e
    if last:
        raise last
    return None


def fetch_long_short_ratio(ccy: str = "BTC", period: str = "5m") -> Dict[str, Any]:
    from okx.endpoints import LONG_SHORT_RATIO

    try:
        data = _okx_get(LONG_SHORT_RATIO, {"ccy": ccy, "period": period})
        if not data:
            return {"ok": False, "ratio": None}
        row = data[0]
        ratio = float(row[1])
        return {
            "ok": True,
            "ratio": ratio,
            "ts": int(row[0]),
            "signal": float(np.clip((ratio - 1.0) * 2.0, -1.0, 1.0)),
            "n": len(data),
        }
    except Exception as e:
        logger.warning("long-short failed: %s", e)
        return {"ok": False, "ratio": None, "error": str(e)}


def fetch_open_interest(inst_id: str = "BTC-USDT-SWAP") -> Dict[str, Any]:
    from okx.endpoints import OPEN_INTEREST

    try:
        data = _okx_get(OPEN_INTEREST, {"instType": "SWAP", "instId": inst_id})
        if not data:
            return {"ok": False}
        oi = float(data[0].get("oi") or 0)
        return {"ok": True, "oi": oi, "oi_ccy": float(data[0].get("oiCcy") or 0)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def fetch_funding(inst_id: str = "BTC-USDT-SWAP") -> Dict[str, Any]:
    from okx.endpoints import FUNDING_RATE

    try:
        data = _okx_get(FUNDING_RATE, {"instId": inst_id})
        if not data:
            return {"ok": False}
        rate = float(data[0].get("fundingRate") or 0)
        return {"ok": True, "funding_rate": rate, "signal": float(np.clip(-rate * 500, -1, 1))}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def compute_volume_momentum(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or len(df) < 30:
        return {"ok": False}
    close = df["close"].astype(float)
    vol = (
        df["vol"].astype(float)
        if "vol" in df.columns
        else df.get("volume", pd.Series(1.0, index=df.index)).astype(float)
    )
    ret = close.pct_change()
    mom_5 = float(ret.iloc[-5:].sum())
    mom_20 = float(ret.iloc[-20:].sum())
    vol_ma = float(vol.iloc[-20:].mean() or 1e-9)
    vol_ratio = float(vol.iloc[-1] / vol_ma) if vol_ma else 1.0
    last_ret = float(ret.iloc[-1] or 0)
    vol_signal = float(np.tanh((vol_ratio - 1.0) * np.sign(last_ret + 1e-12)))
    mom_signal = float(np.tanh(mom_5 * 80 + mom_20 * 20))
    price = float(close.iloc[-1])
    mcap = price * BTC_CIRCULATING_APPROX
    return {
        "ok": True,
        "momentum_5": mom_5,
        "momentum_20": mom_20,
        "mom_signal": mom_signal,
        "volume_ratio": vol_ratio,
        "vol_signal": vol_signal,
        "price": price,
        "mcap_proxy_usd": mcap,
        "mcap_signal": 0.0,
    }


def fetch_polymarket_btc(limit: int = 8, spot_price: Optional[float] = None) -> Dict[str, Any]:
    """兼容旧接口 → 多主题 Polymarket 因子。"""
    try:
        from data.polymarket import collect_polymarket_factors

        data = collect_polymarket_factors(spot_price=spot_price)
        if data.get("ok") and limit:
            data = dict(data)
            data["markets"] = (data.get("markets") or [])[: max(6, limit)]
        return data
    except Exception as e:
        logger.warning("polymarket failed: %s", e)
        return {"ok": False, "error": str(e), "markets": [], "signal": 0.0}


def collect_macro_bundle(candles: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """一次采集全部宏观特征，失败项软降级。"""
    out: Dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "volume": {},
        "momentum": {},
        "long_short": {},
        "funding": {},
        "oi": {},
        "polymarket": {},
        "composite_score": 0.0,
    }
    vm = compute_volume_momentum(candles) if candles is not None else {"ok": False}
    out["volume"] = {"ratio": vm.get("volume_ratio"), "signal": vm.get("vol_signal"), "ok": vm.get("ok")}
    out["momentum"] = {
        "mom5": vm.get("momentum_5"),
        "mom20": vm.get("momentum_20"),
        "signal": vm.get("mom_signal"),
        "ok": vm.get("ok"),
        "price": vm.get("price"),
        "mcap_proxy_usd": vm.get("mcap_proxy_usd"),
    }
    out["long_short"] = fetch_long_short_ratio()
    out["funding"] = fetch_funding()
    out["oi"] = fetch_open_interest()

    spot = vm.get("price") if vm.get("ok") else None
    out["polymarket"] = fetch_polymarket_btc(spot_price=spot)

    parts = []
    weights = []
    if vm.get("ok") and vm.get("vol_signal") is not None:
        parts.append(float(vm["vol_signal"]))
        weights.append(0.15)
    if vm.get("ok") and vm.get("mom_signal") is not None:
        parts.append(float(vm["mom_signal"]))
        weights.append(0.20)
    if out["long_short"].get("ok") and out["long_short"].get("signal") is not None:
        parts.append(float(out["long_short"]["signal"]))
        weights.append(0.15)
    if out["funding"].get("ok") and out["funding"].get("signal") is not None:
        parts.append(float(out["funding"]["signal"]))
        weights.append(0.15)
    if out["polymarket"].get("ok") and out["polymarket"].get("signal") is not None:
        parts.append(float(out["polymarket"]["signal"]))
        weights.append(0.35)  # Polymarket 主题更丰富，略提高权重

    if parts and weights:
        w = np.asarray(weights, dtype=float)
        p = np.asarray(parts, dtype=float)
        out["composite_score"] = float(np.clip(np.average(p, weights=w), -1.0, 1.0))
    else:
        out["composite_score"] = 0.0
    out["parts_n"] = len(parts)
    return out
