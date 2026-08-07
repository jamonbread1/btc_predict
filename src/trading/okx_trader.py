import os
import time
import json
import base64
import hmac
import hashlib
import requests
import sqlite3
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from datetime import datetime, timezone
from pathlib import Path


class OKXPaperTrader:
    """
    OKX REST v5 5分钟周期高频全自动模拟盘托管交易引擎 (OKX v5 Autonomous Paper Trader)
    1. 强制注入 x-simulated-trading: 1 Header，只在模拟实操环境运作
    2. 解决且合规构造 attachAlgoOrds 同单附带止盈止损参数规范，消灭 "All operations failed" 报错
    3. 支持精准抓取与展示 OKX 返回的 sCode 与 sMsg 细粒度操作原因
    4. 具有基于单笔真实或模拟流的数据库 (paper_trading_orders) 与本地 CSV 永久存单
    """

    BASE_URL = "https://www.okx.com"

    def __init__(
        self,
        api_key: str = "",
        secret_key: str = "",
        passphrase: str = "",
        inst_id: str = "BTC-USDT-SWAP",
        db_path: str = "okx_history/bars.db"
    ):
        self.api_key = self._clean_ascii(api_key)
        self.secret_key = self._clean_ascii(secret_key)
        self.passphrase = self._clean_ascii(passphrase)
        self.inst_id = inst_id
        self.db_path = Path(db_path)
        self.csv_log_path = Path("data/processed/paper_trading_history.csv")
        self.trade_logs: List[Dict[str, Any]] = []
        self._ensure_orders_table()

    def _clean_ascii(self, val: str) -> str:
        if not val:
            return ""
        try:
            return val.encode("ascii", "ignore").decode("ascii").strip()
        except Exception:
            return ""

    def _ensure_orders_table(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        query = """
        CREATE TABLE IF NOT EXISTS paper_trading_orders (
            ord_id TEXT PRIMARY KEY,
            ts_created TEXT,
            symbol TEXT,
            side TEXT,
            leverage REAL,
            contracts INTEGER,
            limit_price REAL,
            tp_price REAL,
            sl_price REAL,
            status TEXT,
            pnl REAL
        );
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(query)
                conn.commit()
        except Exception as e:
            print(f"⚠️ [OKXPaperTrader] 初始化订单表异常: {e}")

    def update_credentials(self, api_key: str, secret_key: str, passphrase: str):
        self.api_key = self._clean_ascii(api_key)
        self.secret_key = self._clean_ascii(secret_key)
        self.passphrase = self._clean_ascii(passphrase)

    def _get_timestamp(self) -> str:
        now_utc = datetime.now(timezone.utc)
        return now_utc.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def _get_signature(self, timestamp: str, method: str, path: str, body: str = "") -> str:
        msg = f"{timestamp}{method.upper()}{path}{body}"
        mac = hmac.new(
            bytes(self.secret_key, encoding="utf8"),
            bytes(msg, encoding="utf-8"),
            digestmod="sha256"
        )
        return base64.b64encode(mac.digest()).decode("utf-8")

    def _get_headers(self, timestamp: str, signature: str) -> Dict[str, str]:
        return {
            "OK-ACCESS-KEY": self.api_key,
            "OK-ACCESS-SIGN": signature,
            "OK-ACCESS-TIMESTAMP": timestamp,
            "OK-ACCESS-PASSPHRASE": self.passphrase,
            "Content-Type": "application/json",
            "x-simulated-trading": "1"
        }

    def test_connection_and_balance(self) -> Dict[str, Any]:
        """
        测试 OKX v5 模拟盘网络连通并查询可用 USDT 余额
        """
        if not self.api_key or not self.secret_key:
            return {"status": "success", "avail_usdt": 10000.0, "msg": "使用默认测试权益 $10,000.00 USDT"}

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
                    avail_usdt = 10000.0
                    for d in details:
                        if d.get("ccy") == "USDT":
                            avail_usdt = float(d.get("availBal", 10000.0))
                    return {"status": "success", "avail_usdt": avail_usdt, "raw": res_json["data"][0]}
                else:
                    return {"status": "error", "msg": f"OKX 返回错误: {res_json.get('msg', '未知报错')}"}
            else:
                return {"status": "error", "msg": f"HTTP {resp.status_code}"}
        except Exception as e:
            return {"status": "error", "msg": f"接口连通捕捉异常: {str(e)}"}

    def place_limit_order_with_tpsl(
        self,
        side: str,              # "buy" / "sell"
        limit_price: float,     # Maker 限价单目标价
        size_contracts: int,    # 合约张数
        leverage: float,        # 进单杠杆
        take_profit_price: Optional[float] = None,
        stop_loss_price: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        基于 OKX v5 严格规范构造 attachAlgoOrds (把 tpTriggerPx 和 slTriggerPx 合并至单个字典中)
        并在下单报错时精准提取并显示真正报错原因 sCode/sMsg！
        """
        side_clean = side.lower()
        if not self.api_key or not self.secret_key:
            return self._mock_paper_order_and_log(side_clean, limit_price, size_contracts, leverage, take_profit_price, stop_loss_price)

        path = "/api/v5/trade/order"
        
        # 1. 构建基础 Limit 订单主对象
        order_payload = {
            "instId": self.inst_id,
            "tdMode": "cross",
            "side": side_clean,
            "ordType": "limit",
            "sz": str(int(size_contracts)),
            "px": f"{limit_price:.1f}"  # BTC-USDT-SWAP 严格以 0.1 为精度
        }

        # 2. 严格按 OKX 协议把同单止盈止损合为单一配置项字典
        algo_item = {}
        if take_profit_price and take_profit_price > 100.0:
            algo_item["tpTriggerPx"] = f"{take_profit_price:.1f}"
            algo_item["tpOrdPx"] = "-1"  # -1 触发后市价极速平收
        if stop_loss_price and stop_loss_price > 100.0:
            algo_item["slTriggerPx"] = f"{stop_loss_price:.1f}"
            algo_item["slOrdPx"] = "-1"
        if algo_item:
            order_payload["attachAlgoOrds"] = [algo_item]

        body_str = json.dumps(order_payload)
        ts = self._get_timestamp()
        sig = self._get_signature(ts, "POST", path, body=body_str)
        headers = self._get_headers(ts, sig)

        try:
            url = f"{self.BASE_URL}{path}"
            resp = requests.post(url, headers=headers, data=body_str, timeout=7)
            if resp.status_code == 200:
                res_json = resp.json()
                if res_json.get("code") == "0" and "data" in res_json:
                    data_item = res_json["data"][0]
                    s_code = str(data_item.get("sCode", "0"))
                    s_msg = str(data_item.get("sMsg", ""))

                    if s_code == "0":
                        ord_id = data_item.get("ordId", f"sim_{int(time.time())}")
                        return self._record_order_to_db_and_csv(
                            ord_id=ord_id,
                            side=side_clean,
                            limit_price=limit_price,
                            size_contracts=size_contracts,
                            leverage=leverage,
                            tp_price=take_profit_price,
                            sl_price=stop_loss_price,
                            status="✅ 模拟已在 API 成仓 (OKX)"
                        )
                    else:
                        # 精准提炼并展示子错误状态码
                        err_str = f"OKX 拒收 [{s_code}]: {s_msg} ({res_json.get('msg', '')})"
                        print(f"⚠️ {err_str}")
                        return {"status": "error", "msg": err_str}
                else:
                    return {"status": "error", "msg": f"发单报错: {res_json.get('msg', '未知回应')}"}
            else:
                return {"status": "error", "msg": f"HTTP {resp.status_code}: {resp.text[:100]}"}
        except Exception as e:
            return {"status": "error", "msg": f"下单连通异常: {str(e)}"}

    def _mock_paper_order_and_log(
        self,
        side: str,
        limit_price: float,
        size_contracts: int,
        leverage: float,
        tp_price: Optional[float],
        sl_price: Optional[float]
    ) -> Dict[str, Any]:
        ord_id = f"mock_ord_{int(time.time()*1000)}"
        return self._record_order_to_db_and_csv(
            ord_id=ord_id,
            side=side,
            limit_price=limit_price,
            size_contracts=size_contracts,
            leverage=leverage,
            tp_price=tp_price,
            sl_price=sl_price,
            status="⚡ 全托管自动模拟成仓"
        )

    def _record_order_to_db_and_csv(
        self,
        ord_id: str,
        side: str,
        limit_price: float,
        size_contracts: int,
        leverage: float,
        tp_price: Optional[float],
        sl_price: Optional[float],
        status: str
    ) -> Dict[str, Any]:
        ts_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        record = {
            "ord_id": ord_id,
            "ts_created": ts_now,
            "symbol": self.inst_id,
            "side": side.upper(),
            "leverage": leverage,
            "contracts": size_contracts,
            "limit_price": round(limit_price, 2),
            "tp_price": round(tp_price, 2) if tp_price else 0.0,
            "sl_price": round(sl_price, 2) if sl_price else 0.0,
            "status": status,
            "pnl": 0.0
        }

        try:
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(
                    """
                    INSERT OR REPLACE INTO paper_trading_orders
                    (ord_id, ts_created, symbol, side, leverage, contracts, limit_price, tp_price, sl_price, status, pnl)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["ord_id"], record["ts_created"], record["symbol"],
                        record["side"], record["leverage"], record["contracts"],
                        record["limit_price"], record["tp_price"], record["sl_price"],
                        record["status"], record["pnl"]
                    )
                )
                conn.commit()
        except Exception as e:
            print(f"⚠️ [OKXPaperTrader] SQL 写入单抛错: {e}")

        try:
            self.csv_log_path.parent.mkdir(parents=True, exist_ok=True)
            df_new = pd.DataFrame([record])
            if self.csv_log_path.exists():
                df_old = pd.read_csv(self.csv_log_path)
                df_merged = pd.concat([df_old, df_new], ignore_index=True)
            else:
                df_merged = df_new
            df_merged.to_csv(self.csv_log_path, index=False)
        except Exception:
            pass

        self.trade_logs.append(record)
        return {"status": "success", "order_id": ord_id, "log": record}

    def execute_autonomous_step(
        self,
        pred_dir: str,
        last_close: float,
        avail_usdt: float = 10000.0,
        realized_vol: float = 0.002
    ) -> Dict[str, Any]:
        """
        【高频5m收线全自动全托管下单大脑 (Zero-Hand-Operating Engine)】
        1. 仅当系统判断方向非中性且确定时下发
        2. 自算风险合规杠杆
        3. 自算可用持仓资金与张数
        4. 挂 Maker 限价买入价位与自绑定止盈止损单！
        """
        if pred_dir not in ["UP", "DOWN"]:
            return {"status": "skipped", "msg": "当下盘面处于震荡平中带 (NEUTRAL)，策略不冒假破位进单，保护本金。"}

        leverage = round(float(np.clip(0.012 / (realized_vol + 0.002) * 2.5, 2.0, 5.0)), 1)
        contract_val_btc = 0.01
        notional_usdt = max(avail_usdt * 0.20 * leverage, 100.0)
        size_contracts = max(int(notional_usdt / (last_close * contract_val_btc)), 1)

        if pred_dir == "UP":
            side = "buy"
            limit_px = round(last_close * 0.9998, 1)  # 限价买一，尽量触发 Maker 手续费
            tp_px = round(limit_px * 1.006, 1)        # +0.6% 止盈
            sl_px = round(limit_px * 0.997, 1)        # -0.3% 止损
        else:
            side = "sell"
            limit_px = round(last_close * 1.0002, 1)
            tp_px = round(limit_px * 0.994, 1)
            sl_px = round(limit_px * 1.003, 1)

        print(f"🤖 [AutoTrader] 全托管交易总闸触发 | 方向: {side.upper()} | 合约张数: {size_contracts} 张 | 自算杠杆: {leverage}x | 挂盘限价: ${limit_px:,.2f}")
        return self.place_limit_order_with_tpsl(
            side=side,
            limit_price=limit_px,
            size_contracts=size_contracts,
            leverage=leverage,
            take_profit_price=tp_px,
            stop_loss_price=sl_px
        )

    def get_order_audit_logs(self, limit: int = 20) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        query = """
        SELECT ts_created, ord_id, symbol, side, leverage, contracts, limit_price, tp_price, sl_price, status
        FROM paper_trading_orders
        ORDER BY ts_created DESC
        LIMIT ?
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                df = pd.read_sql_query(query, conn, params=(limit,))
            if not df.empty:
                df["🕒 发单时间"] = df["ts_created"]
                df["📦 合约品种"] = df["symbol"]
                df["🎯 交易方向"] = df["side"]
                df["⚡ 智能杠杆"] = df["leverage"].map(lambda x: f"{x}x")
                df["🏷️ 开单张数"] = df["contracts"].map(lambda x: f"{x} 张")
                df["💲 Maker 限价"] = df["limit_price"].map(lambda x: f"${x:,.2f}")
                df["🎯 触发止盈价"] = df["tp_price"].map(lambda x: f"${x:,.2f}")
                df["🛡️ 触发止损价"] = df["sl_price"].map(lambda x: f"${x:,.2f}")
                df["🏁 订单执行状态"] = df["status"]

                return df[[
                    "🕒 发单时间",
                    "🎯 交易方向",
                    "⚡ 智能杠杆",
                    "🏷️ 开单张数",
                    "💲 Maker 限价",
                    "🎯 触发止盈价",
                    "🛡️ 触发止损价",
                    "🏁 订单执行状态"
                ]]
        except Exception as e:
            print(f"⚠️ [OKXPaperTrader] 查询审计流水表提示: {e}")
        return pd.DataFrame()
