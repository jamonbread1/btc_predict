"""Polymarket 因子。

主信号：官方 BTC 5 分钟涨跌系列
  https://polymarket.com/event/btc-updown-5m-{window_ts}
  Gamma: /events?slug=btc-updown-5m-{window_ts}
  outcomes = [Up, Down]，outcomePrices[0] = P(Up)

辅信号：长周期 BTC 价格/政策/宏观主题（弱权重）。
"""

from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

logger = logging.getLogger("data.polymarket")

GAMMA = "https://gamma-api.polymarket.com"
UA = {"User-Agent": "btc_predict/1.2 (+research)"}
TAG_CRYPTO = 21
TAG_BITCOIN = 100196

# 官方 5m 系列 slug：btc-updown-5m-{unix_start}
BTC_5M_SLUG_RE = re.compile(r"^btc-updown-5m-(\d{10})$")
SERIES_SLUG_5M = "btc-up-or-down-5m"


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


def _parse_outcomes(m: Dict[str, Any]) -> List[str]:
    raw = m.get("outcomes")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = None
    if isinstance(raw, list):
        return [str(x) for x in raw]
    return ["Up", "Down"]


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


def _window_start_5m(ts: Optional[float] = None) -> int:
    """当前（或给定）UTC 时间对齐到 5 分钟窗口起点（Unix 秒）。"""
    t = int(ts if ts is not None else time.time())
    return t - (t % 300)


def _slug_5m(window_ts: int) -> str:
    return f"btc-updown-5m-{int(window_ts)}"


def fetch_btc_5m_market(window_ts: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """
    按确定性 slug 拉取单场 BTC 5m Up/Down 盘口。
    例: btc-updown-5m-1786265700
    """
    ws = int(window_ts) if window_ts is not None else _window_start_5m()
    slug = _slug_5m(ws)
    try:
        data = _get("/events", {"slug": slug}, timeout=4.0)
        events = data if isinstance(data, list) else data.get("events") or []
        if not events:
            return None
        ev = events[0]
        markets = ev.get("markets") or []
        if not markets:
            return None
        m = markets[0] if isinstance(markets[0], dict) else None
        if not m:
            return None
        outcomes = _parse_outcomes(m)
        up_p, down_p = _parse_prices(m)
        if up_p is None:
            return None
        # 确保 Up 对应 prices[0]；若 outcomes 顺序相反则交换
        if outcomes and outcomes[0].lower() in ("down", "no", "跌"):
            up_p, down_p = down_p, up_p
        bid = m.get("bestBid")
        ask = m.get("bestAsk")
        mid = None
        try:
            if bid is not None and ask is not None:
                mid = (float(bid) + float(ask)) / 2.0
        except Exception:
            mid = None
        prob = float(mid) if mid is not None else float(up_p)
        return {
            "ok": True,
            "slug": slug,
            "window_ts": ws,
            "title": ev.get("title") or m.get("question") or slug,
            "prob_up": float(np.clip(prob, 0.01, 0.99)),
            "prob_down": float(np.clip(1.0 - prob, 0.01, 0.99)),
            "outcome_prices": [up_p, down_p],
            "best_bid": float(bid) if bid is not None else None,
            "best_ask": float(ask) if ask is not None else None,
            "last_trade": m.get("lastTradePrice"),
            "volume": _vol(m),
            "liquidity": float(m.get("liquidityNum") or m.get("liquidity") or 0),
            "active": bool(m.get("active")),
            "closed": bool(m.get("closed")),
            "end_date": m.get("endDate") or ev.get("endDate"),
            "event_start": m.get("eventStartTime") or ev.get("startTime"),
            "url": f"https://polymarket.com/event/{slug}",
        }
    except Exception as e:
        logger.debug("btc 5m slug %s fail: %s", slug, e)
        return None


def fetch_btc_5m_current_and_neighbors(n_back: int = 2, n_fwd: int = 1) -> Dict[str, Any]:
    """
    当前窗口 + 邻近窗口（处理刚换窗/API 延迟）。
    优先返回：未关闭且最接近当前时间的活跃盘；否则最近一场。
    """
    now = time.time()
    cur = _window_start_5m(now)
    candidates: List[int] = []
    for i in range(-n_back, n_fwd + 1):
        candidates.append(cur + i * 300)
    # 也试「下一根未开」与「刚结束」
    found: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_btc_5m_market, ts): ts for ts in candidates}
        for fut in as_completed(futs, timeout=8):
            try:
                row = fut.result()
                if row and row.get("ok"):
                    found.append(row)
            except Exception:
                continue

    if not found:
        # 关键词兜底：series 活跃列表
        try:
            data = _get(
                "/events",
                {
                    "active": "true",
                    "closed": "false",
                    "limit": 15,
                    "order": "startTime",
                    "ascending": "false",
                    "slug": SERIES_SLUG_5M,  # 有时无效，下面再搜
                },
                timeout=4.0,
            )
        except Exception:
            data = []
        # 更稳：按 bitcoin tag + 过滤 slug
        try:
            data2 = _get(
                "/events",
                {
                    "tag_id": TAG_BITCOIN,
                    "active": "true",
                    "closed": "false",
                    "limit": 20,
                    "order": "startTime",
                    "ascending": "false",
                },
                timeout=4.0,
            )
            if isinstance(data2, list):
                data = (data if isinstance(data, list) else []) + data2
        except Exception:
            pass
        for ev in data if isinstance(data, list) else []:
            slug = str(ev.get("slug") or "")
            if not BTC_5M_SLUG_RE.match(slug):
                continue
            markets = ev.get("markets") or []
            if not markets:
                continue
            m = markets[0]
            up_p, down_p = _parse_prices(m)
            if up_p is None:
                continue
            outcomes = _parse_outcomes(m)
            if outcomes and outcomes[0].lower() in ("down", "no"):
                up_p, down_p = down_p, up_p
            m_slug = BTC_5M_SLUG_RE.match(slug)
            ws = int(m_slug.group(1)) if m_slug else 0
            found.append({
                "ok": True,
                "slug": slug,
                "window_ts": ws,
                "title": ev.get("title") or "",
                "prob_up": float(np.clip(up_p, 0.01, 0.99)),
                "prob_down": float(np.clip((down_p if down_p is not None else 1 - up_p), 0.01, 0.99)),
                "volume": _vol(m),
                "active": bool(m.get("active")),
                "closed": bool(m.get("closed")),
                "url": f"https://polymarket.com/event/{slug}",
            })

    if not found:
        return {"ok": False, "error": "no_btc_5m_market", "markets": []}

    # 选「当前窗优先，否则最近未关闭」
    def _score(r: Dict[str, Any]) -> Tuple[int, float]:
        ws = int(r.get("window_ts") or 0)
        active = 0 if r.get("closed") else 1
        dist = abs(ws - cur)
        return (-active, dist)

    found.sort(key=_score)
    best = found[0]
    signal = float(np.clip((best["prob_up"] - 0.5) * 2.0, -1.0, 1.0))
    return {
        "ok": True,
        "prob_up": best["prob_up"],
        "prob_down": best["prob_down"],
        "signal": signal,
        "slug": best.get("slug"),
        "window_ts": best.get("window_ts"),
        "title": best.get("title"),
        "url": best.get("url"),
        "volume": best.get("volume"),
        "markets": found[:6],
        "n": len(found),
        "source": "btc-updown-5m",
    }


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
    if "updown-5m" in t or "up or down" in t and "5" in t:
        return "btc_5m"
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
    """
    综合因子：
    - 主：BTC 5m Up/Down 官方系列（与预测目标同频）权重 ~0.70
    - 辅：长周期主题 权重 ~0.30
    """
    out: Dict[str, Any] = {
        "ok": False,
        "ts": datetime.now(timezone.utc).isoformat(),
        "signal": 0.0,
        "signals": {},
        "markets": [],
        "n_markets": 0,
        "sources": [],
    }

    # ---- 主：5m 涨跌盘 ----
    btc5 = fetch_btc_5m_current_and_neighbors(n_back=2, n_fwd=1)
    sources: List[str] = []
    if btc5.get("ok"):
        sources.append(f"btc5m:{btc5.get('slug')}")
        out["btc_5m"] = {
            "prob_up": btc5["prob_up"],
            "prob_down": btc5["prob_down"],
            "signal": btc5["signal"],
            "slug": btc5.get("slug"),
            "window_ts": btc5.get("window_ts"),
            "url": btc5.get("url"),
            "title": btc5.get("title"),
            "n": btc5.get("n"),
        }
        out["avg_yes_prob"] = btc5["prob_up"]
        out["markets"] = btc5.get("markets") or []
        out["n_markets"] = int(btc5.get("n") or 0)
    else:
        out["btc_5m"] = {"ok": False, "error": btc5.get("error")}

    # ---- 辅：主题（快速 2 tag）----
    events: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {
            ex.submit(_fetch_events_by_tag, TAG_BITCOIN, 6): "tag_bitcoin",
            ex.submit(_fetch_events_by_tag, TAG_CRYPTO, 6): "tag_crypto",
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
    # 去掉 5m updown（已单独处理）
    rows = [r for r in rows if "updown-5m" not in str(r.get("slug") or "").lower()]
    seen_q, deduped = set(), []
    for r in rows:
        k = r["question"].lower()
        if k in seen_q:
            continue
        seen_q.add(k)
        deduped.append(r)
    rows = deduped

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

    # 合成：5m 主权重 0.70
    parts = []
    if btc5.get("ok"):
        parts.append((float(btc5["signal"]), 0.70, 1))
    parts.extend([
        (btc["signal"], 0.15, btc.get("n") or 0),
        (fed["signal"], 0.08, fed.get("n") or 0),
        (policy["signal"], 0.05, policy.get("n") or 0),
        (geo["signal"], 0.02, geo.get("n") or 0),
    ])
    num = den = 0.0
    for s, w, n in parts:
        if n <= 0 and w < 0.5:
            continue
        num += s * w
        den += w
    composite = float(np.clip(num / den if den else 0.0, -1.0, 1.0))

    show = list(out.get("markets") or [])[:4]
    show += sorted(rows, key=lambda x: x.get("volume") or 0, reverse=True)[:6]

    out.update({
        "ok": bool(btc5.get("ok") or rows),
        "signal": composite,
        "signals": {
            "btc_5m": out.get("btc_5m") or {},
            "btc_price": btc,
            "fed_macro": fed,
            "crypto_policy": policy,
            "geopolitics": geo,
        },
        "bucket_counts": {k: len(v) for k, v in buckets.items() if v},
        "markets": show,
        "n_markets": len(show),
        "sources": sources,
        "spot_used": spot_price,
    })
    if not out["ok"]:
        out["error"] = "no_markets"
    return out


def fetch_polymarket_btc(limit: int = 8, spot_price: Optional[float] = None) -> Dict[str, Any]:
    data = collect_polymarket_factors(spot_price=spot_price)
    if data.get("ok"):
        data = dict(data)
        data["markets"] = (data.get("markets") or [])[: max(6, limit)]
    return data
