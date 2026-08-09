"""
Polymarket 多主题情绪因子（Gamma API，无需鉴权）。

覆盖：
- BTC 价格阶梯 / 目标价隐含分布
- 加密监管与政策
- Fed / 宏观风险（降息、衰退、战争等）

输出统一到 [-1, 1] 的方向信号，并附带可读市场列表供 UI。
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

logger = logging.getLogger("data.polymarket")

GAMMA = "https://gamma-api.polymarket.com"
UA = {"User-Agent": "btc_predict/0.9"}

# 文档与社区常用 tag（可能随平台调整，失败时回退 keyword）
TAG_CRYPTO = 21
TAG_BITCOIN = 100196
TAG_POLITICS = 2

_PRICE_RE = re.compile(
    r"\$?\s*([0-9]{2,3}(?:,[0-9]{3})*(?:\.[0-9]+)?|[0-9]{4,6})\s*k?",
    re.I,
)


def _get(path: str, params: Optional[Dict[str, Any]] = None, timeout: float = 12.0) -> Any:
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
    """从 'above $64,000' / 'reach 100k' 等文本抽价格。"""
    q = question.lower().replace(",", "")
    # 优先 k 后缀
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


def _fetch_events_by_tag(tag_id: int, limit: int = 15) -> List[Dict[str, Any]]:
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
        )
        return data if isinstance(data, list) else []
    except Exception as e:
        logger.warning("polymarket tag %s failed: %s", tag_id, e)
        return []


def _fetch_events_search(q: str, limit: int = 8) -> List[Dict[str, Any]]:
    try:
        body = _get("/public-search", {"q": q, "limit_per_type": limit})
        if isinstance(body, dict):
            return list(body.get("events") or [])
        return []
    except Exception as e:
        logger.debug("public-search %s failed: %s", q, e)
        return []


def _fetch_top_volume_events(limit: int = 50) -> List[Dict[str, Any]]:
    try:
        data = _get(
            "/events",
            {
                "active": "true",
                "closed": "false",
                "order": "volume24hr",
                "ascending": "false",
                "limit": limit,
            },
        )
        return data if isinstance(data, list) else []
    except Exception as e:
        logger.warning("top volume events failed: %s", e)
        return []


def _classify(question: str, event: str = "") -> str:
    t = f"{question} {event}".lower()
    if any(k in t for k in ("bitcoin", "btc", "ethereum", "eth ", "crypto", "solana")):
        if any(k in t for k in ("above", "below", "reach", "hit", "price", "between")):
            return "btc_price"
        if any(k in t for k in ("etf", "sec", "clarity", "regulation", "ban", "spot etf")):
            return "crypto_policy"
        return "crypto_other"
    if any(k in t for k in ("fed", "fomc", "rate cut", "interest rate", "powell")):
        return "fed"
    if any(k in t for k in ("recession", "inflation", "cpi", "tariff", "gdp")):
        return "macro"
    if any(k in t for k in ("war", "ceasefire", "iran", "taiwan", "nuclear")):
        return "geopolitics"
    return "other"


def _btc_price_signal(rows: List[Dict[str, Any]], spot: Optional[float] = None) -> Dict[str, Any]:
    """
    价格阶梯：
    - 'above $X'：yes 高 → 看涨（相对当前价）
    - 'reach $X' 远高于现价且 yes 低是常态；用成交量加权 yes 偏离
    - 隐含中位数：above 类 yes≈0.5 附近的 strike
    """
    above = [r for r in rows if "above" in r["question"].lower() or "over" in r["question"].lower()]
    reach = [r for r in rows if "reach" in r["question"].lower() or "hit" in r["question"].lower()]
    below = [r for r in rows if "below" in r["question"].lower() or "under" in r["question"].lower()]

    signals = []
    weights = []

    for r in above:
        strike = r.get("strike")
        yes = r["yes_prob"]
        w = max(1.0, np.log1p(r.get("volume") or 0))
        if strike and spot and spot > 0:
            # 相对现价：虚值 above 仍有高 yes → 强看涨
            moneyness = (strike - spot) / spot
            # 若虚值 5% 仍有 40%+ 概率，偏多；实值应接近 1
            expected = float(np.clip(0.55 - 3.0 * moneyness, 0.05, 0.95))
            edge = yes - expected
            signals.append(float(np.clip(edge * 2.5, -1, 1)))
            weights.append(w)
        else:
            signals.append(float(np.clip((yes - 0.5) * 2.0, -1, 1)))
            weights.append(w)

    for r in below:
        yes = r["yes_prob"]
        w = max(1.0, np.log1p(r.get("volume") or 0))
        # below 高 yes → 看跌
        signals.append(float(np.clip((0.5 - yes) * 2.0, -1, 1)))
        weights.append(w)

    for r in reach:
        strike = r.get("strike")
        yes = r["yes_prob"]
        w = max(1.0, np.log1p(r.get("volume") or 0))
        if strike and spot and strike > spot * 1.02:
            # 上行目标：yes 相对「距离」偏高则看涨
            dist = (strike - spot) / spot
            fair = float(np.exp(-8.0 * dist))  # 粗略衰减
            signals.append(float(np.clip((yes - fair) * 3.0, -1, 1)))
            weights.append(w * 0.7)

    if not signals:
        # 退化：所有 btc_price 的 yes 均值
        probs = [r["yes_prob"] for r in rows if r.get("yes_prob") is not None]
        if not probs:
            return {"signal": 0.0, "n": 0, "implied_median": None}
        avg = float(np.mean(probs))
        return {"signal": float(np.clip((avg - 0.5) * 1.5, -1, 1)), "n": len(probs), "implied_median": None}

    warr = np.asarray(weights, dtype=float)
    sarr = np.asarray(signals, dtype=float)
    sig = float(np.clip(np.average(sarr, weights=warr), -1, 1))

    # 隐含中位数：above 曲线 yes 最接近 0.5 的 strike
    implied = None
    cand = [(r["strike"], abs(r["yes_prob"] - 0.5), r["yes_prob"]) for r in above if r.get("strike")]
    if cand:
        cand.sort(key=lambda x: x[1])
        implied = cand[0][0]

    return {
        "signal": sig,
        "n": len(signals),
        "implied_median": implied,
        "n_above": len(above),
        "n_reach": len(reach),
        "n_below": len(below),
    }


def _theme_signal(rows: List[Dict[str, Any]], bullish_keywords: List[str], bearish_keywords: List[str]) -> Dict[str, Any]:
    """通用：问题含 bullish 词且 yes 高 → 多；含 bearish 词且 yes 高 → 空。"""
    if not rows:
        return {"signal": 0.0, "n": 0}
    scores, weights = [], []
    for r in rows:
        q = r["question"].lower()
        yes = r["yes_prob"]
        w = max(1.0, np.log1p(r.get("volume") or 0))
        direction = 0
        if any(k in q for k in bullish_keywords):
            direction = 1
        elif any(k in q for k in bearish_keywords):
            direction = -1
        else:
            # 无明确方向：极端 yes 略作噪声抑制
            scores.append(0.0)
            weights.append(w * 0.3)
            continue
        edge = (yes - 0.5) * 2.0 * direction
        scores.append(float(np.clip(edge, -1, 1)))
        weights.append(w)
    if not scores:
        return {"signal": 0.0, "n": 0}
    sig = float(np.clip(np.average(scores, weights=weights), -1, 1))
    return {"signal": sig, "n": len(scores)}


def _fed_macro_signal(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Fed / 宏观：
    - rate cut / 降息 yes 高 → 风险偏好偏多（加密常受益）
    - recession / 衰退 yes 高 → 偏空
    - 保持利率 / hike 视同偏紧
    """
    return _theme_signal(
        rows,
        bullish_keywords=["cut", "cuts", "ease", "easing", "lower rates", "50 bps cut", "25 bps cut"],
        bearish_keywords=["hike", "increase rates", "recession", "stagflation", "no cut", "hold rates"],
    )


def _policy_signal(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return _theme_signal(
        rows,
        bullish_keywords=["etf approved", "clarity act", "pass", "signed", "legal", "spot etf"],
        bearish_keywords=["ban", "restrict", "sec sue", "lawsuit", "reject", "delay"],
    )


def collect_polymarket_factors(spot_price: Optional[float] = None) -> Dict[str, Any]:
    """主入口：多源拉取 → 分类 → 合成因子。"""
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

    for tag, name in ((TAG_BITCOIN, "tag_bitcoin"), (TAG_CRYPTO, "tag_crypto")):
        ev = _fetch_events_by_tag(tag, limit=12)
        if ev:
            events.extend(ev)
            sources.append(f"{name}:{len(ev)}")

    for q in ("bitcoin", "fed decision", "rate cut", "crypto etf", "recession"):
        ev = _fetch_events_search(q, limit=6)
        if ev:
            events.extend(ev)
            sources.append(f"search:{q}:{len(ev)}")

    # 高成交里再捞一轮宏观
    top = _fetch_top_volume_events(40)
    macro_kw = ("fed", "rate", "recession", "inflation", "bitcoin", "btc", "crypto", "etf", "sec")
    for e in top:
        title = str(e.get("title") or "").lower()
        if any(k in title for k in macro_kw):
            events.append(e)
    if top:
        sources.append(f"top_vol_filter:{len(top)}")

    # 去重 event id
    seen = set()
    uniq_events = []
    for e in events:
        eid = e.get("id") or e.get("slug") or id(e)
        if eid in seen:
            continue
        seen.add(eid)
        uniq_events.append(e)

    rows = _flatten_events(uniq_events)
    # market 去重
    seen_q = set()
    deduped = []
    for r in rows:
        key = r["question"].lower()
        if key in seen_q:
            continue
        seen_q.add(key)
        deduped.append(r)
    rows = deduped

    if not rows:
        out["error"] = "no_markets"
        out["sources"] = sources
        return out

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "btc_price": [],
        "crypto_policy": [],
        "crypto_other": [],
        "fed": [],
        "macro": [],
        "geopolitics": [],
        "other": [],
    }
    for r in rows:
        cat = _classify(r["question"], r.get("event") or "")
        buckets.setdefault(cat, []).append(r)

    btc = _btc_price_signal(buckets.get("btc_price") or [], spot=spot_price)
    fed = _fed_macro_signal((buckets.get("fed") or []) + (buckets.get("macro") or []))
    policy = _policy_signal(buckets.get("crypto_policy") or [])
    geo = _theme_signal(
        buckets.get("geopolitics") or [],
        bullish_keywords=["ceasefire", "peace", "de-escalat"],
        bearish_keywords=["war", "strike", "invasion", "blockade", "nuclear"],
    )

    # 合成：BTC 价格主导，Fed/政策次之
    parts = [
        (btc["signal"], 0.45, "btc_price"),
        (fed["signal"], 0.25, "fed_macro"),
        (policy["signal"], 0.20, "crypto_policy"),
        (geo["signal"], 0.10, "geopolitics"),
    ]
    # 仅对有样本的主题加权
    active = [(s, w, n) for s, w, n in parts if abs(s) > 1e-9 or n in ("btc_price",)]
    # 用各主题 n 调节：无样本则降权
    n_map = {
        "btc_price": btc.get("n") or 0,
        "fed_macro": fed.get("n") or 0,
        "crypto_policy": policy.get("n") or 0,
        "geopolitics": geo.get("n") or 0,
    }
    num = den = 0.0
    for s, w, name in parts:
        if n_map.get(name, 0) <= 0 and name != "btc_price":
            continue
        num += s * w
        den += w
    composite = float(np.clip(num / den if den else 0.0, -1.0, 1.0))

    # UI 展示：按成交量取 Top
    show = sorted(rows, key=lambda x: x.get("volume") or 0, reverse=True)[:12]

    out.update(
        {
            "ok": True,
            "signal": composite,
            "avg_yes_prob": float(np.mean([r["yes_prob"] for r in rows])),
            "signals": {
                "btc_price": btc,
                "fed_macro": fed,
                "crypto_policy": policy,
                "geopolitics": geo,
            },
            "bucket_counts": {k: len(v) for k, v in buckets.items() if v},
            "markets": show,
            "n_markets": len(rows),
            "sources": sources,
            "spot_used": spot_price,
        }
    )
    return out


# 兼容旧名
def fetch_polymarket_btc(limit: int = 8, spot_price: Optional[float] = None) -> Dict[str, Any]:
    data = collect_polymarket_factors(spot_price=spot_price)
    if data.get("ok"):
        data["markets"] = (data.get("markets") or [])[: max(6, limit)]
    return data
