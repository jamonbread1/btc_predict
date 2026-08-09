"""Polymarket 多主题情绪因子（快速版：少请求、短超时）。"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

logger = logging.getLogger("data.polymarket")

GAMMA = "https://gamma-api.polymarket.com"
UA = {"User-Agent": "btc_predict/0.9"}
TAG_CRYPTO = 21
TAG_BITCOIN = 100196


def _get(path: str, params: Optional[Dict[str, Any]] = None, timeout: float = 4.0) -> Any:
    r = requests.get(f"{GAMMA}{path}", params=params or {}, timeout=timeout, headers=UA)
    r.raise_for_status()
    return r.json()


def _parse_prices(m: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    prices = m.get("outcomePrices") or m.get("outcome_prices")
    if isinstance(prices, str):
        try:
            prices = json.loads(prices)
        except Exception:
            prices = None
    if not isinstance(prices, list) or not prices:
        return None, None
    try:
        yes_p = float(prices[0])
        no_p = float(prices[1]) if len(prices) > 1 else 1.0 - yes_p
        return yes_p, no_p
    except Exception:
        return None, None


def _vol(m: Dict[str, Any]) -> float:
    for k in ("volume24hr", "volume_24hr", "volumeNum", "volume"):
        v = m.get(k)
        if v is None:
            continue
        try:
            return float(v)
        except Exception:
            continue
    return 0.0


def _extract_strike(question: str) -> Optional[float]:
    q = question.lower().replace(",", "")
    m = re.search(r"(?:above|below|reach|hit|over|under)\s*\$?\s*([0-9]+(?:\.[0-9]+)?)\s*k\b", q)
    if m:
        return float(m.group(1)) * 1000.0
    m = re.search(r"\$\s*([0-9]{4,6}(?:\.[0-9]+)?)", q)
    if m:
        return float(m.group(1))
    m = re.search(r"\b([0-9]{5,6})\b", q)
    if m:
        return float(m.group(1))
    return None


def _market_row(m: Dict[str, Any], event_title: str = "") -> Optional[Dict[str, Any]]:
    q = str(m.get("question") or m.get("title") or "").strip()
    if not q:
        return None
    yes_p, no_p = _parse_prices(m)
    if yes_p is None:
        return None
    return {
        "question": q[:140],
        "event": (event_title or "")[:100],
        "yes_prob": round(yes_p, 4),
        "no_prob": round(no_p, 4) if no_p is not None else None,
        "volume": _vol(m),
        "slug": m.get("slug"),
        "strike": _extract_strike(q),
        "end_date": m.get("endDate") or m.get("end_date"),
    }


def _flatten_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for e in events or []:
        title = str(e.get("title") or "")
        for m in e.get("markets") or []:
            if not isinstance(m, dict):
                continue
            if m.get("closed") is True or m.get("active") is False:
                continue
            row = _market_row(m, title)
            if row:
                rows.append(row)
    return rows


def _fetch_events_by_tag(tag_id: int, limit: int = 10) -> List[Dict[str, Any]]:
    try:
        data = _get(
            "/events",
            {
                "tag_id": tag_id,
                "active": "true",
                "closed": "false",
                "order": "volume24hr",
                "ascending": "false",
                "limit": limit,
            },
            timeout=4.0,
        )
        return data if isinstance(data, list) else []
    except Exception as e:
        logger.warning("polymarket tag %s failed: %s", tag_id, e)
        return []


def _classify(question: str, event: str = "") -> str:
    t = f"{question} {event}".lower()
    if any(k in t for k in ("bitcoin", "btc", "ethereum", "crypto")):
        if any(k in t for k in ("above", "below", "reach", "hit", "price", "between")):
            return "btc_price"
        if any(k in t for k in ("etf", "sec", "clarity", "regulation", "ban")):
            return "crypto_policy"
        return "crypto_other"
    if any(k in t for k in ("fed", "fomc", "rate cut", "powell")):
        return "fed"
    if any(k in t for k in ("recession", "inflation", "cpi", "tariff")):
        return "macro"
    if any(k in t for k in ("war", "ceasefire", "iran", "nuclear")):
        return "geopolitics"
    return "other"


def _btc_price_signal(rows: List[Dict[str, Any]], spot: Optional[float] = None) -> Dict[str, Any]:
    above = [r for r in rows if "above" in r["question"].lower() or "over" in r["question"].lower()]
    signals, weights = [], []
    for r in above:
        strike, yes = r.get("strike"), r["yes_prob"]
        w = max(1.0, np.log1p(r.get("volume") or 0))
        if strike and spot and spot > 0:
            moneyness = (strike - spot) / spot
            expected = float(np.clip(0.55 - 3.0 * moneyness, 0.05, 0.95))
            signals.append(float(np.clip((yes - expected) * 2.5, -1, 1)))
        else:
            signals.append(float(np.clip((yes - 0.5) * 2.0, -1, 1)))
        weights.append(w)
    if not signals:
        probs = [r["yes_prob"] for r in rows if r.get("yes_prob") is not None]
        if not probs:
            return {"signal": 0.0, "n": 0, "implied_median": None}
        avg = float(np.mean(probs))
        return {"signal": float(np.clip((avg - 0.5) * 1.5, -1, 1)), "n": len(probs), "implied_median": None}
    sig = float(np.clip(np.average(signals, weights=weights), -1, 1))
    implied = None
    cand = [(r["strike"], abs(r["yes_prob"] - 0.5)) for r in above if r.get("strike")]
    if cand:
        cand.sort(key=lambda x: x[1])
        implied = cand[0][0]
    return {"signal": sig, "n": len(signals), "implied_median": implied}


def _theme_signal(rows: List[Dict[str, Any]], bullish: List[str], bearish: List[str]) -> Dict[str, Any]:
    if not rows:
        return {"signal": 0.0, "n": 0}
    scores, weights = [], []
    for r in rows:
        q, yes = r["question"].lower(), r["yes_prob"]
        w = max(1.0, np.log1p(r.get("volume") or 0))
        if any(k in q for k in bullish):
            scores.append(float(np.clip((yes - 0.5) * 2, -1, 1)))
            weights.append(w)
        elif any(k in q for k in bearish):
            scores.append(float(np.clip((0.5 - yes) * 2, -1, 1)))
            weights.append(w)
    if not scores:
        return {"signal": 0.0, "n": 0}
    return {"signal": float(np.clip(np.average(scores, weights=weights), -1, 1)), "n": len(scores)}


def collect_polymarket_factors(spot_price: Optional[float] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "ok": False,
        "ts": datetime.now(timezone.utc).isoformat(),
        "signal": 0.0,
        "signals": {},
        "markets": [],
        "n_markets": 0,
        "sources": [],
    }
    events: List[Dict[str, Any]] = []
    sources: List[str] = []

    # 仅并行 2 个 tag，避免串行 8+ 次请求卡死页面
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {
            ex.submit(_fetch_events_by_tag, TAG_BITCOIN, 8): "tag_bitcoin",
            ex.submit(_fetch_events_by_tag, TAG_CRYPTO, 8): "tag_crypto",
        }
        for fut in as_completed(futs, timeout=8):
            name = futs[fut]
            try:
                ev = fut.result()
                if ev:
                    events.extend(ev)
                    sources.append(f"{name}:{len(ev)}")
            except Exception as e:
                logger.warning("pm future %s: %s", name, e)

    seen, uniq = set(), []
    for e in events:
        eid = e.get("id") or e.get("slug") or id(e)
        if eid in seen:
            continue
        seen.add(eid)
        uniq.append(e)

    rows = _flatten_events(uniq)
    seen_q, deduped = set(), []
    for r in rows:
        k = r["question"].lower()
        if k in seen_q:
            continue
        seen_q.add(k)
        deduped.append(r)
    rows = deduped
    if not rows:
        out["error"] = "no_markets"
        out["sources"] = sources
        return out

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        cat = _classify(r["question"], r.get("event") or "")
        buckets.setdefault(cat, []).append(r)

    btc = _btc_price_signal(buckets.get("btc_price") or [], spot=spot_price)
    fed = _theme_signal(
        (buckets.get("fed") or []) + (buckets.get("macro") or []),
        ["cut", "ease", "lower rates"],
        ["hike", "recession", "no cut"],
    )
    policy = _theme_signal(
        buckets.get("crypto_policy") or [],
        ["etf", "clarity", "pass", "signed"],
        ["ban", "restrict", "reject"],
    )
    geo = _theme_signal(
        buckets.get("geopolitics") or [],
        ["ceasefire", "peace"],
        ["war", "strike", "nuclear"],
    )

    parts = [
        (btc["signal"], 0.50, btc.get("n") or 0),
        (fed["signal"], 0.25, fed.get("n") or 0),
        (policy["signal"], 0.15, policy.get("n") or 0),
        (geo["signal"], 0.10, geo.get("n") or 0),
    ]
    num = den = 0.0
    for s, w, n in parts:
        if n <= 0 and w < 0.45:
            continue
        num += s * w
        den += w
    composite = float(np.clip(num / den if den else 0.0, -1.0, 1.0))
    show = sorted(rows, key=lambda x: x.get("volume") or 0, reverse=True)[:10]

    out.update({
        "ok": True,
        "signal": composite,
        "avg_yes_prob": float(np.mean([r["yes_prob"] for r in rows])),
        "signals": {"btc_price": btc, "fed_macro": fed, "crypto_policy": policy, "geopolitics": geo},
        "bucket_counts": {k: len(v) for k, v in buckets.items() if v},
        "markets": show,
        "n_markets": len(rows),
        "sources": sources,
        "spot_used": spot_price,
    })
    return out


def fetch_polymarket_btc(limit: int = 8, spot_price: Optional[float] = None) -> Dict[str, Any]:
    data = collect_polymarket_factors(spot_price=spot_price)
    if data.get("ok"):
        data = dict(data)
        data["markets"] = (data.get("markets") or [])[: max(6, limit)]
    return data
