import os
import time
import json
import base64
import hmac
import hashlib
import requests
import pandas as pd
from typing import Dict, Any, Optional, List
from datetime import datetime, timezone


class OKXPaperTrader:
    """
    OKX REST v5 模拟盘高频 5分钟 K线限价交易下单引擎 (OKX v5 Simulated Paper Trader)
    1. 强制注入 x-simulated-trading: 1 Header，100% 只在 OKX 模拟实操仿真环境运转
    2. 支持基于 AI 预测的高精买多/卖空限价单 (Limit Order Placement)
    3. 支持同单挂载限价止盈 (Take-Profit) 与 止损 (Stop-Loss)
    4. 支持 5分钟周期超时未成限价单的自动撤单与轮转护航 (Auto Cancel & Replace)
    """

    BASE_URL = "https://www.okx.com"

    def __init__(
        self,
        api_key: str = "",
        secret_key: str = "",
        passphrase: str = "",
        inst_id: str = "BTC-USDT-SWAP"
    ):
        self.api_key = api_key
        self.secret_key = secret_key
        self.passphrase = passphrase
        self.inst_id = inst_id
        self.trade_logs: List[Dict[str, Any]] = []

    def _get_timestamp(self) -> str:
        """
        获取合规 ISO 8601 UTC 时间戳, 如 2026-08-07T13:00:00.123Z
        """
        now_utc = datetime.now(timezone.utc)
        return now_utc.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def _get_signature(self, timestamp: str, method: str, path: str, body: str = "") -> str:
        """
        计算 HMAC SHA256 签名 (OKX API v5 鉴权标准)
        message = timestamp + method + requestPath + body
        """
        msg = f"{timestamp}{method.upper()}{path}{body}"
        mac = hmac.new(
            bytes(self.secret_key, encoding="utf8"),
            bytes(msg, encoding="utf-8"),
            digestmod="sha256"
        )
        d = mac.digest()
        return base64.b64encode(d).decode("utf-8")

    def _get_headers(self, timestamp: str, signature: str) -> Dict[str, str]:
        """
        构造 OKX v5 API 鉴权 Header，强制附带 x-simulated-trading: 1 进入模拟盘
        """
        return {
            "OK-ACCESS-KEY": self.api_key,
            "OK-ACCESS-SIGN": signature,
            "OK-ACCESS-TIMESTAMP": timestamp,
            "OK-ACCESS-PASSPHRASE": self.passphrase,
            "Content-Type": "application/json",
            "x-simulated-trading": "1"  # 【关键】OKX 模拟盘仿真模式官方头部，确保0真实实金风险
        }

    def test_connection_and_balance(self) -> Dict[str, Any]:
        """
        测试 OKX v5 模拟盘网络连通并查询模拟账户可用 USDT 余额
        """
        if not self.api_key or not self.secret_key:
            return {"status": "error", "msg": "API Key 或 Secret Key 凭据未录入"}

        path = "/api/v5/account/balance?ccy=USDT"
        ts = self._get_timestamp()
        sig = self._get_signature(ts, "GET", path)
        headers = self._get_headers(ts, sig)

        try:
            url = f"{self.BASE_URL}{path}"
            resp = requests.get(url, headers=headers, timeout=6)
            if resp.status_code == 200:
                res_json = resp.json()
                if res_json.get("code") == "0" and "data" in res_json:
                    details = res_json["data"][0].get("details", [])
                    avail_usdt = 0.0
                    for d in details:
                        if d.get("ccy") == "USDT":
                            avail_usdt = float(d.get("availBal", 0.0))
                    return {
                        "status": "success",
                        "avail_usdt": avail_usdt,
                        "raw": res_json["data"][0]
                    }
                else:
                    return {"status": "error", "msg": f"OKX 返回错误代码: {res_json.get('msg', '未知')}"}
            else:
                return {"status": "error", "msg": f"HTTP {resp.status_code}: {resp.text[:100]}"}
        except Exception as e:
            return {"status": "error", "msg": f"网络连通捕获异常: {str(e)}"}

    def place_limit_order_with_tpsl(
        self,
        side: str,              # "buy" (做多) 或 "sell" (做空)
        limit_price: float,     # 挂限价单目标进场价 (Maker 优先)
        size: str = "1",        # 合约张数 (默认 1 张)
        take_profit_price: Optional[float] = None,
        stop_loss_price: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        基于 AI 预测信号，向 OKX 模拟盘发送高精【限价挂单 (Limit Order)】
        同步内嵌止盈触发价 (take_profit_price) 与止损触发价 (stop_loss_price)
        """
        if not self.api_key or not self.secret_key:
            # 仿真本地回档：如果没有传 Key，返回模拟发单日志，让任何环境均可直观测试演示
            return self._mock_paper_order(side, limit_price, size, take_profit_price, stop_loss_price)

        path = "/api/v5/trade/order"
        
        # 组装 OKX v5 发单 payload
        order_payload = {
            "instId": self.inst_id,
            "tdMode": "cross",            # 全仓模式
            "side": side.lower(),         # "buy" / "sell"
            "ordType": "limit",           # 核心：限价单模式 (Maker 低手续费/可撤销)
            "sz": str(size),
            "px": f"{limit_price:.2f}"
        }

        # 附加止盈止损条件规则
        attach_algos = []
        if take_profit_price and take_profit_price > 100.0:
            attach_algos.append({
                "tpTriggerPx": f"{take_profit_price:.2f}",
                "tpOrdPx": "-1",          # "-1" 表示触发后市价快成止盈
            })
        if stop_loss_price and stop_loss_price > 100.0:
            attach_algos.append({
                "slTriggerPx": f"{stop_loss_price:.2f}",
                "slOrdPx": "-1"
            })
        if attach_algos:
            # OKX v5 支持同时挂在 order payload 的 attachAlgoOrds 下
            order_payload["attachAlgoOrds"] = attach_algos

        body_str = json.dumps(order_payload)
        ts = self._get_timestamp()
        sig = self._get_signature(ts, "POST", path, body=body_str)
        headers = self._get_headers(ts, sig)

        try:
            url = f"{self.BASE_URL}{path}"
            resp = requests.post(url, headers=headers, data=body_str, timeout=6)
            if resp.status_code == 200:
                res_json = resp.json()
                if res_json.get("code") == "0" and "data" in res_json:
                    ord_id = res_json["data"][0].get("ordId", f"sim_{int(time.time())}")
                    order_log = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "ord_id": ord_id,
                        "side": side.upper(),
                        "limit_price": f"${limit_price:,.2f}",
                        "take_profit": f"${take_profit_price:,.2f}" if take_profit_price else "无",
                        "stop_loss": f"${stop_loss_price:,.2f}" if stop_loss_price else "无",
                        "size": size,
                        "status": "✅ 模拟单已提交 (API)"
                    }
                    self.trade_logs.append(order_log)
                    return {"status": "success", "order_id": ord_id, "log": order_log}
                else:
                    return {"status": "error", "msg": f"发单失败: {res_json.get('msg')}"}
            else:
                return {"status": "error", "msg": f"HTTP {resp.status_code}: {resp.text[:100]}"}
        except Exception as e:
            return {"status": "error", "msg": f"下单异常: {str(e)}"}

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """
        超时未成交的限价单调用撤销 (/api/v5/trade/cancel-order)，保障下一周期出新单
        """
        if not self.api_key:
            return {"status": "success", "msg": "本地调试单默认解除"}

        path = "/api/v5/trade/cancel-order"
        body_dict = {"instId": self.inst_id, "ordId": order_id}
        body_str = json.dumps(body_dict)
        ts = self._get_timestamp()
        sig = self._get_signature(ts, "POST", path, body=body_str)
        headers = self._get_headers(ts, sig)

        try:
            url = f"{self.BASE_URL}{path}"
            resp = requests.post(url, headers=headers, data=body_str, timeout=5)
            if resp.status_code == 200:
                return {"status": "success", "ordId": order_id}
        except Exception as e:
            pass
        return {"status": "error"}

    def _mock_paper_order(
        self,
        side: str,
        limit_price: float,
        size: str,
        tp_price: Optional[float],
        sl_price: Optional[float]
    ) -> Dict[str, Any]:
        """
        当未键入 API Key 时或用于无联网体验演示：在内存中创建真实感标准的模拟发单单据日志
        """
        ord_id = f"mock_{int(time.time() * 1000)}"
        order_log = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "ord_id": ord_id,
            "side": side.upper(),
            "limit_price": f"${limit_price:,.2f}",
            "take_profit": f"${tp_price:,.2f}" if tp_price else "无",
            "stop_loss": f"${sl_price:,.2f}" if sl_price else "无",
            "size": size,
            "status": "⚡ 仿真测试限价挂单在列"
        }
        self.trade_logs.append(order_log)
        return {"status": "success", "order_id": ord_id, "log": order_log}
