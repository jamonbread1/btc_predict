"""
OKX 模拟盘限价 + TP/SL。
保留关键修复：对冲模式下必须传 posSide。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any, Dict, Optional

import requests

from src.utils.logger import get_logger

log = get_logger("trading.okx")


class OKXPaperTrader:
    BASE = "https://www.okx.com"

    def __init__(self, api_key: str = "", secret_key: str = "", passphrase: str = "", simulated: bool = True):
        self.api_key = api_key
        self.secret_key = secret_key
        self.passphrase = passphrase
        self.simulated = simulated
        self.inst_id = "BTC-USDT-SWAP"
        self._http = requests.Session()

    def _headers(self, method: str, path: str, body: str = "") -> Dict[str, str]:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
        prehash = f"{ts}{method}{path}{body}"
        sign = base64.b64encode(
            hmac.new(self.secret_key.encode(), prehash.encode(), hashlib.sha256).digest()
        ).decode()
        h = {
            "OK-ACCESS-KEY": self.api_key,
            "OK-ACCESS-SIGN": sign,
            "OK-ACCESS-TIMESTAMP": ts,
            "OK-ACCESS-PASSPHRASE": self.passphrase,
            "Content-Type": "application/json",
        }
        if self.simulated:
            h["x-simulated-trading"] = "1"
        return h

    def place_limit_with_tpsl(
        self,
        side: str,
        limit_price: float,
        size_contracts: float = 1,
        leverage: float = 2.0,
        take_profit: Optional[float] = None,
        stop_loss: Optional[float] = None,
        td_mode: str = "cross",
    ) -> Dict[str, Any]:
        pos_side = "long" if side == "buy" else "short"
        path = "/api/v5/trade/order"
        payload: Dict[str, Any] = {
            "instId": self.inst_id,
            "tdMode": td_mode,
            "side": side,
            "posSide": pos_side,
            "ordType": "limit",
            "px": str(round(limit_price, 1)),
            "sz": str(size_contracts),
        }
        if take_profit is not None or stop_loss is not None:
            algo: Dict[str, Any] = {}
            if take_profit is not None:
                algo["tpTriggerPx"] = str(round(take_profit, 1))
                algo["tpOrdPx"] = "-1"
            if stop_loss is not None:
                algo["slTriggerPx"] = str(round(stop_loss, 1))
                algo["slOrdPx"] = "-1"
            payload["attachAlgoOrds"] = [algo]

        body = json.dumps(payload)
        if not self.api_key:
            return {"status": "dry_run", "payload": payload, "msg": "未配置 API Key，仅返回 payload"}

        try:
            lev_path = "/api/v5/account/set-leverage"
            lev_body = json.dumps({
                "instId": self.inst_id, "lever": str(leverage),
                "mgnMode": td_mode, "posSide": pos_side,
            })
            self._http.post(
                self.BASE + lev_path, data=lev_body,
                headers=self._headers("POST", lev_path, lev_body), timeout=15,
            )
            r = self._http.post(
                self.BASE + path, data=body,
                headers=self._headers("POST", path, body), timeout=15,
            )
            data = r.json()
            ok = str(data.get("code")) == "0"
            return {"status": "success" if ok else "error", "raw": data, "payload": payload}
        except Exception as e:
            log.exception("place order failed")
            return {"status": "error", "msg": str(e), "payload": payload}
