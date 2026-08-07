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
    1. 强制注入 x-simulated-trading: 1 Header，只在模拟环境运作
    2. 自动解决 'latin-1' codec 凭据非 ASCII 字符或换行误贴引起的崩溃，执行凭据规范纯化
    3. 支持高频全自动交易：自适应动态计算合约杠杆、下单张数与限价进盘/平仓
    4. 将交易出单和成平流水永久归档至 SQLite (bars.db -> paper_trading_orders 表) 与 CSV 日志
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
        """
        【根本解决 latin-1 无法编码非 ASCII 或回车等错误】:
        把凭据中所有中文字符、全角符号、换行符、不可见字符全自动清洗掉！
        """
        if not val:
            return ""
        try:
            return val.encode("ascii", "ignore").decode("ascii").strip()
        except Exception:
            return ""

    def _ensure_orders_table(self):
        """
        在 SQLite 主数据库 okx_history/bars.db 创建永久模拟交易单表 paper_trading_orders
        """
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
            print(f"⚠️ [OKXPaperTrader] 初始化订单存储表异常: {e}")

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
            "x-simulated-trading": "1"  # OKX v5 官方模拟实操鉴权头部
        }

    def test_connection_and_balance(self) -> Dict[str, Any]:
        """
        联通 OKX 模拟盘查询模拟账户余额 (默认可用本金或实得模拟本金)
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
                    return {"status": "error", "msg": f"OKX 提示: {res_json.get('msg', '未知响应')}"}
            else:
                return {"status": "error", "msg": f"HTTP {resp.status_code}"}
        except Exception as e:
            return {"status": "error", "msg": f"接口连通提示: {str(e)}"}

    def place_limit_order_with_tpsl(
        self,
        side: str,              # "buy" / "sell"
        limit_price: float,     # Maker 限价单开仓价
        size_contracts: int,    # 张数
        leverage: float,        # 开单杠杆
        take_profit_price: Optional[float] = None,
        stop_loss_price: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        发射包含挂仓、附带止盈止损在内的高精模拟单，并将单据久存至 SQLite 审计库
        """
        side_clean = side.lower()
        if not self.api_key or not self.secret_key:
            return self._mock_paper_order_and_log(side_clean, limit_price, size_contracts, leverage, take_profit_price, stop_loss_price)

        path = "/api/v5/trade/order"
        order_payload = {
            "instId": self.inst_id,
            "tdMode": "cross",
            "side": side_clean,
            "ordType": "limit",
            "sz": str(int(size_contracts)),
            "px": f"{limit_price:.1f}"
        }

        attach_algos = []
        if take_profit_price and take_profit_price > 100.0:
            attach_algos.append({
                "tpTriggerPx": f"{take_profit_price:.1f}",
                "tpOrdPx": "-1"
            })
        if stop_loss_price and stop_loss_price > 100.0:
            attach_algos.append({
                "slTriggerPx": f"{stop_loss_price:.1f}",
                "slOrdPx": "-1"
            })
        if attach_algos:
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
                    return self._record_order_to_db_and_csv(
                        ord_id=ord_id,
                        side=side_clean,
                        limit_price=limit_price,
                        size_contracts=size_contracts,
                        leverage=leverage,
                        tp_price=take_profit_price,
                        sl_price=stop_loss_price,
                        status="✅ 模拟成交记录在单 (API)"
                    )
                else:
                    return {"status": "error", "msg": f"发单提示: {res_json.get('msg')}"}
            else:
                return {"status": "error", "msg": f"HTTP {resp.status_code}: {resp.text[:80]}"}
        except Exception as e:
            return {"status": "error", "msg": f"下单提示: {str(e)}"}

    def _mock_paper_order_and_log(
        self,
        side: str,
        limit_price: float,
        size_contracts: int,
        leverage: float,
        tp_price: Optional[float],
        sl_price: Optional[float]
    ) -> Dict[str, Any]:
        """
        默认自适应高精仿真：向纸面模拟单审计表中打入标准的订单生命日志
        """
        ord_id = f"mock_ord_{int(time.time()*1000)}"
        return self._record_order_to_db_and_csv(
            ord_id=ord_id,
            side=side,
            limit_price=limit_price,
            size_contracts=size_contracts,
            leverage=leverage,
            tp_price=tp_price,
            sl_price=sl_price,
            status="⚡ 模拟高频自动挂出"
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
        """
        把实发模拟单持久化存进 SQLite: paper_trading_orders 表 及 CSV 日志，用于后期实盘参验
        """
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

        # 1. 存 SQLite bars.db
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
            print(f"⚠️ [OKXPaperTrader] 写入数据库抛错: {e}")

        # 2. 存 CSV 日志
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
        【高频5m收线全托管智能发单大脑 (Zero-Hand-Operating Auto Engine)】:
        - 完全根据当前的 AI 预测策略判断，全自动规划杠杆、自动规划张数并自动下发带止盈止损限价单
        - 用户仅需管启动开关，发单平仓资金控制全部自动！
        """
        if pred_dir not in ["UP", "DOWN"]:
            return {"status": "skipped", "msg": "当前为 NEUTRAL 盘整段，无持多/空风险，自动空仓保护。"}

        # 1. 自适应全托管风险与杠杆计算
        # 高方差震荡下自动压缩为 2x 保护资金，温和稳当波段赋予 5x 合同
        leverage = round(float(np.clip(0.012 / (realized_vol + 0.002) * 2.5, 2.0, 5.0)), 1)

        # 2. 全自动合约张数测算 (每次动用账户可用本金约 20%，转换为合约张数)
        # BTC-USDT-SWAP 永续每张通常合值为 0.01 BTC
        contract_val_btc = 0.01
        notional_usdt = max(avail_usdt * 0.20 * leverage, 100.0)
        size_contracts = max(int(notional_usdt / (last_close * contract_val_btc)), 1)

        # 3. 规划发发限价点位及止盈止损
        if pred_dir == "UP":
            side = "buy"
            limit_px = round(last_close * 0.9998, 1)  # 限价买一，极省 Maker 手续费
            tp_px = round(limit_px * 1.006, 1)        # +0.6% 止盈
            sl_px = round(limit_px * 0.997, 1)        # -0.3% 止损
        else:
            side = "sell"
            limit_px = round(last_close * 1.0002, 1)
            tp_px = round(limit_px * 0.994, 1)
            sl_px = round(limit_px * 1.003, 1)

        print(f"🤖 [AutoTrader] 发射全托管指令 | 方向: {side.upper()} | 建议张数: {size_contracts} 张 | 杠杆: {leverage}x | 限价: ${limit_px:,.2f}")
        return self.place_limit_order_with_tpsl(
            side=side,
            limit_price=limit_px,
            size_contracts=size_contracts,
            leverage=leverage,
            take_profit_price=tp_px,
            stop_loss_price=sl_px
        )

    def get_order_audit_logs(self, limit: int = 15) -> pd.DataFrame:
        """
        查询存盘的模拟订单审计记录 paper_trading_orders 表，提供后期真实参对
        """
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
                df["🕒 创建时间"] = df["ts_created"]
                df["📦 交易对"] = df["symbol"]
                df["🎯 多空方向"] = df["side"]
                df["⚡ 自适应杠杆"] = df["leverage"].map(lambda x: f"{x}x")
                df["🏷️ 开单张数"] = df["contracts"].map(lambda x: f"{x} 张")
                df["💲 Maker 限价"] = df["limit_price"].map(lambda x: f"${x:,.2f}")
                df["🎯 止盈触发价"] = df["tp_price"].map(lambda x: f"${x:,.2f}")
                df["🛡️ 止损保护价"] = df["sl_price"].map(lambda x: f"${x:,.2f}")
                df["🏁 订单执行状态"] = df["status"]

                return df[[
                    "🕒 创建时间",
                    "🎯 多空方向",
                    "⚡ 自适应杠杆",
                    "🏷️ 开单张数",
                    "💲 Maker 限价",
                    "🎯 止盈触发价",
                    "🛡️ 止损保护价",
                    "🏁 订单执行状态"
                ]]
        except Exception as e:
            print(f"⚠️ [OKXPaperTrader] 查询单据日志抛错: {e}")
        return pd.DataFrame()
