"""情绪数据抓取：Fear & Greed 指数 + 多源 RSS 新闻情绪 → sentiment 表（因子引擎数据源）。

- Fear & Greed：alternative.me 免费 API（免密钥），同步顺带回填最近 30 天日值
- 新闻情绪：CoinDesk / The Block / Bitcoinist RSS 标题，轻量关键词词典打分
  （可解释、零依赖；不是 NLP 模型，强度有限，仅作弱因子）
- 节流：默认 30 分钟才实际同步一次（F&G 每天只更新一次，RSS 变化慢）
- 离线/接口失败软返回，绝不影响行情主流程
"""
from __future__ import annotations

import re
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree

import requests

from src.utils.db import connect as db_connect
from src.utils.db import schema_write_lock
from src.utils.logger import get_logger

log = get_logger("data.sentiment")

FNG_URL = "https://api.alternative.me/fng/"
RSS_SOURCES = {
    "coindesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "theblock": "https://www.theblock.co/rss.xml",
    "bitcoinist": "https://bitcoinist.com/feed/",
}

_POS = {
    "surge", "surges", "rally", "rallies", "bullish", "breakout", "soars", "soar",
    "gains", "gain", "record", "all-time high", "ath", "adoption", "inflow", "inflows",
    "approve", "approves", "approval", "approved", "etf", "upgrade", "climb", "climbs",
    "jump", "jumps", "recover", "recovery", "rebound", "accumulate", "accumulation",
    "green", "boost", "boosted", "milestone", "bull",
}
_NEG = {
    "crash", "crashes", "plunge", "plunges", "bearish", "selloff", "sell-off",
    "dump", "dumps", "drops", "drop", "falls", "fall", "tumbles", "tumble",
    "fear", "panic", "hack", "hacked", "exploit", "ban", "bans", "lawsuit", "sued",
    "sec", "probe", "liquidation", "liquidations", "liquidated", "outflow", "outflows",
    "fraud", "collapse", "warning", "downgrade", "reject", "rejects", "rejection",
    "rejected", "fine", "fined", "penalty", "red", "plummet", "plummets", "bear",
}
_WORD_RE = re.compile(r"[a-z][a-z\-']+")


class SentimentFetcher:
    def __init__(self, symbol: str = "BTC-USDT-SWAP", db_path: str = "okx_history/bars.db", config=None):
        self.symbol = symbol
        self.db_path = Path(db_path)
        from src.config import get_config
        self.config = config or get_config()
        cfg = self.config.get_section("sentiment") or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.min_interval_s = int(cfg.get("min_interval_seconds", 1800))
        self.news_lookback_h = int(cfg.get("news_lookback_hours", 12))
        self._last_sync = 0.0
        self._http = requests.Session()
        self._http.headers.update({"User-Agent": "btc-predict/1.2 (+research)"})
        try:
            self._ensure_schema()
        except Exception as e:
            log.warning("sentiment schema init soft-fail: %s", e)

    def _ensure_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with schema_write_lock():
            with db_connect(self.db_path, wal=True) as conn:
                conn.execute("""CREATE TABLE IF NOT EXISTS sentiment (
                    symbol TEXT NOT NULL, ts INTEGER NOT NULL,
                    fng REAL, fng_class TEXT, news_score REAL, news_n INTEGER,
                    PRIMARY KEY (symbol, ts));""")
                conn.commit()

    # ------------------------------------------------------------------ sync
    def sync(self, force: bool = False) -> Dict[str, Any]:
        if not self.enabled:
            return {"status": "disabled"}
        if not force and (time.time() - self._last_sync) < self.min_interval_s:
            return {"status": "throttled"}
        self._last_sync = time.time()
        self._ensure_schema()

        wrote = 0
        try:
            for ts, val, cls in self._fetch_fng_history(limit=30):
                wrote += self._upsert(ts, fng=val, fng_class=cls)
        except Exception as e:
            log.info("fng fetch skipped: %s", e)

        try:
            score, n = self._fetch_news_score()
            if n > 0:
                now_floor = (int(time.time()) // 300) * 300
                wrote += self._upsert(now_floor, news_score=score, news_n=n)
            else:
                return {"status": "offline", "fng_rows": wrote, "news_n": 0}
        except Exception as e:
            log.info("news fetch skipped: %s", e)

        log.info("sentiment sync: %s rows written", wrote)
        return {"status": "ok", "rows": wrote}

    def _upsert(self, ts: int, fng: Optional[float] = None, fng_class: Optional[str] = None,
                news_score: Optional[float] = None, news_n: Optional[int] = None) -> int:
        sql = """
        INSERT INTO sentiment (symbol, ts, fng, fng_class, news_score, news_n)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol, ts) DO UPDATE SET
          fng = COALESCE(excluded.fng, sentiment.fng),
          fng_class = COALESCE(excluded.fng_class, sentiment.fng_class),
          news_score = COALESCE(excluded.news_score, sentiment.news_score),
          news_n = COALESCE(excluded.news_n, sentiment.news_n)
        """
        try:
            with db_connect(self.db_path) as conn:
                conn.execute(sql, (self.symbol, int(ts), fng, fng_class, news_score, news_n))
                conn.commit()
            return 1
        except Exception as e:
            log.warning("sentiment upsert failed: %s", e)
            return 0

    # ------------------------------------------------------------------- fng
    def _fetch_fng_history(self, limit: int = 30) -> List[Tuple[int, float, str]]:
        resp = self._http.get(FNG_URL, params={"limit": str(limit)}, timeout=10)
        rows = []
        if resp.status_code == 200:
            for item in (resp.json().get("data") or []):
                try:
                    rows.append((int(item["timestamp"]), float(item["value"]),
                                 str(item.get("value_classification", ""))))
                except Exception:
                    continue
        return rows

    # ------------------------------------------------------------------ news
    def _score_title(self, title: str) -> float:
        words = set(_WORD_RE.findall(title.lower()))
        pos = len(words & _POS)
        neg = len(words & _NEG)
        return (pos - neg) / (pos + neg + 1.0)

    def _fetch_news_score(self) -> Tuple[float, int]:
        now = time.time()
        cutoff = now - self.news_lookback_h * 3600
        scored: List[Tuple[float, float]] = []   # (score, age_hours)
        for name, url in RSS_SOURCES.items():
            try:
                resp = self._http.get(url, timeout=10)
                if resp.status_code != 200:
                    continue
                for title, pub_ts in self._parse_feed(resp.content):
                    if pub_ts is not None and pub_ts < cutoff:
                        continue
                    scored.append((self._score_title(title), max(now - (pub_ts or now), 0) / 3600.0))
            except Exception:
                continue
        if not scored:
            return 0.0, 0
        # 近因加权（半衰期 6 小时）
        import math
        weights = [math.exp(-age / 6.0) for _, age in scored]
        wsum = sum(weights) or 1.0
        agg = sum(s * w for (s, _), w in zip(scored, weights)) / wsum
        return round(float(agg), 4), len(scored)

    @staticmethod
    def _parse_feed(content: bytes) -> List[Tuple[str, Optional[int]]]:
        """RSS item 与 Atom entry 两种格式都支持；返回 (title, unix_ts|None)。"""
        out = []
        try:
            root = ElementTree.fromstring(content)
        except Exception:
            return out

        def _ts(node, names):
            for nm in names:
                el = node.find(nm)
                if el is not None and el.text:
                    try:
                        return int(parsedate_to_datetime(el.text.strip()).timestamp())
                    except Exception:
                        continue
            return None

        for item in root.iter("item"):
            t = item.find("title")
            if t is not None and t.text:
                out.append((t.text.strip(), _ts(item, ("pubDate", "date"))))
        for entry in root.iter("{http://www.w3.org/2005/Atom}entry"):
            t = entry.find("{http://www.w3.org/2005/Atom}title")
            if t is not None and t.text:
                out.append((t.text.strip(), _ts(
                    entry,
                    ("{http://www.w3.org/2005/Atom}published", "{http://www.w3.org/2005/Atom}updated"),
                )))
        return out

    # ----------------------------------------------------------------- query
    def load_series(self, limit: int = 500):
        import pandas as pd
        if not self.db_path.exists():
            return pd.DataFrame()
        try:
            with db_connect(self.db_path, timeout=5.0) as conn:
                df = pd.read_sql_query(
                    "SELECT ts, fng, fng_class, news_score, news_n FROM sentiment "
                    "WHERE symbol=? ORDER BY ts DESC LIMIT ?",
                    conn, params=(self.symbol, int(limit)))
            return df.sort_values("ts").reset_index(drop=True) if not df.empty else df
        except Exception:
            return pd.DataFrame()
