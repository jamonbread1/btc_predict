"""Robust OKX public REST client with correct endpoints + retries."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .endpoints import BASE_URLS, TAKER_VOLUME, TAKER_VOLUME_CONTRACT, CANDLES, TICKER

logger = logging.getLogger("btc_predict.okx")


def _build_session(
    total_retries: int = 5,
    backoff_factor: float = 0.6,
    status_forcelist: tuple = (429, 500, 502, 503, 504),
) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=total_retries,
        connect=total_retries,
        read=total_retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=["GET"],
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": "btc_predict/0.2 (arena)",
            "Accept": "application/json",
        }
    )
    return session


class OKXClient:
    """Public (no-auth) OKX client focused on stability."""

    def __init__(
        self,
        timeout: float = 12.0,
        base_urls: Optional[List[str]] = None,
    ) -> None:
        self.timeout = timeout
        self.base_urls = base_urls or BASE_URLS
        self.session = _build_session()
        self._last_good_base: Optional[str] = None

    def _request(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        max_host_attempts: int = 2,
    ) -> Dict[str, Any]:
        """GET with host failover + logging."""
        params = params or {}
        last_err: Optional[Exception] = None

        hosts = list(self.base_urls)
        if self._last_good_base and self._last_good_base in hosts:
            hosts.remove(self._last_good_base)
            hosts.insert(0, self._last_good_base)

        for host in hosts[:max_host_attempts]:
            url = f"{host.rstrip('/')}{path}"
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 404:
                    logger.warning(
                        "HTTP 404 %s | path=%s params=%s body=%s",
                        resp.status_code,
                        path,
                        params,
                        resp.text[:300],
                    )
                    raise requests.HTTPError(f"404 Not Found: {path}", response=resp)

                resp.raise_for_status()
                data = resp.json()

                if str(data.get("code", "0")) != "0":
                    logger.warning(
                        "OKX business error code=%s msg=%s path=%s",
                        data.get("code"),
                        data.get("msg"),
                        path,
                    )
                self._last_good_base = host
                return data

            except requests.exceptions.SSLError as e:
                last_err = e
                logger.error(
                    "SSL error host=%s path=%s err=%s",
                    host,
                    path,
                    e,
                )
                time.sleep(0.4)
                continue
            except requests.exceptions.RequestException as e:
                last_err = e
                logger.error(
                    "Request failed host=%s path=%s err=%s",
                    host,
                    path,
                    e,
                )
                time.sleep(0.3)
                continue

        raise RuntimeError(
            f"OKX request exhausted path={path} err={last_err}"
        ) from last_err

    def get_taker_volume(
        self,
        ccy: str = "BTC",
        inst_type: str = "CONTRACTS",
        period: str = "5m",
        begin: Optional[str] = None,
        end: Optional[str] = None,
    ) -> List[List[str]]:
        """
        Correct endpoint: /api/v5/rubik/stat/taker-volume
        instType: SPOT | CONTRACTS
        period: 5m, 1H, 1D ...
        Returns list of [ts, sell_vol, buy_vol] (OKX order).
        """
        params: Dict[str, Any] = {
            "ccy": ccy,
            "instType": inst_type,
            "period": period,
        }
        if begin:
            params["begin"] = begin
        if end:
            params["end"] = end

        data = self._request(TAKER_VOLUME, params)
        return data.get("data") or []

    def get_contract_taker_volume(
        self,
        inst_id: str = "BTC-USDT-SWAP",
        period: str = "5m",
    ) -> List[List[str]]:
        """
        Correct contract-specific endpoint:
        /api/v5/rubik/stat/taker-volume-contract
        """
        params = {"instId": inst_id, "period": period}
        data = self._request(TAKER_VOLUME_CONTRACT, params)
        return data.get("data") or []

    def get_candles(
        self,
        inst_id: str = "BTC-USDT",
        bar: str = "1m",
        limit: int = 100,
        after: Optional[str] = None,
        before: Optional[str] = None,
    ) -> List[List[str]]:
        """
        GET /api/v5/market/candles
        Returns newest first: [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
        """
        params: Dict[str, Any] = {
            "instId": inst_id,
            "bar": bar,
            "limit": str(limit),
        }
        if after:
            params["after"] = after
        if before:
            params["before"] = before
        data = self._request(CANDLES, params)
        return data.get("data") or []

    def get_ticker(self, inst_id: str = "BTC-USDT") -> Dict[str, Any]:
        data = self._request(TICKER, {"instId": inst_id})
        rows = data.get("data") or []
        return rows[0] if rows else {}
