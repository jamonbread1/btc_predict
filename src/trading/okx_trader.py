import time
import json
import base64
import hmac
import requests
import sqlite3
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from datetime import datetime, timezone
from pathlib import Path


class OKXPaperTrader:
    """OKX v5 simulated paper trader. Requires posSide for SWAP."""

    BASE_URL = "https://www.okx.com"

    def __init__(
        self,
        api_key: str = "",
        secret_key: str = "",
        passphrase: str = "",
        inst_id: str = "BTC-USDT-SWAP",
        db_path: str = "okx_history/bars.db",
    ):
        self.api_key = self._clean_ascii(api_key)
        self.secret_key = self._clean_ascii(secret_key)
        self.passphrase = self._clean_ascii(passphrase)
        self.inst_id = inst_id
        self.db_path = Path(db_path)
        self.csv_log_path = Path("data/processed/paper_trading_history.csv")
        self.trade_logs: List[Dict[str, Any]] = []
        self.last_raw_response: str = ""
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
        q = """CREATE TABLE IF NOT EXISTS paper_trading_orders (
            ord_id TEXT PRIMARY KEY, ts_created TEXT, symbol TEXT, side TEXT,
            leverage REAL, contracts INTEGER, limit_price REAL, tp_price REAL,
            sl_price REAL, status TEXT, pnl REAL);"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(q)
                conn.commit()
        except Exception as e:
            print(f"[OKXPaperTrader] db init: {e}")

    def update_credentials(self, api_key: str, secret_key: str, passphrase: str):
        self.api_key = self._clean_ascii(api_key)
        self.secret_key = self._clean_ascii(secret_key)
        self.passphrase = self._clean_ascii(passphrase)

    def _get_timestamp(self) -> str:
        now_utc = datetime.now(timezone.utc)
        return now_utc.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def _get_signature(self, timestamp: str, method: str, path: str, body: str = "") -> str:
        msg = f"{timestamp}{method.upper()}{path}{body}"
        mac = hmac.new(bytes(self.secret_key, encoding="utf8"), bytes(msg, encoding="utf-8"), digestmod="sha256")
        return base64.b64encode(mac.digest()).decode("utf-8")

    def _get_headers(self, timestamp: str, signature: str) -> Dict[str, str]:
        return {
            "OK-ACCESS-KEY": self.api_key,
            "OK-ACCESS-SIGN": signature,
            "OK-ACCESS-TIMESTAMP": timestamp,
            "OK-ACCESS-PASSPHRASE": self.passphrase,
            "Content-Type": "application/json",
            "x-simulated-trading": "1",
        }

    def _log_and_print_raw_resp(self, resp: requests.Response, action_name: str) -> str:
        raw_text = resp.text
        self.last_raw_response = f"HTTP {resp.status_code} | {raw_text}"
        print("\n" + "=" * 70)
        print(f"[OKX v5 SIMULATED API RAW HTTP LOG - {action_name}]")
        print(f"  Status: HTTP {resp.status_code}")
        print(f"  Raw Body: {raw_text}")
        print("=" * 70 + "\n")
        return raw_text

    def test_connection_and_balance(self) -> Dict[str, Any]:
        if not self.api_key or not self.secret_key:
            return {"status": "success", "avail_usdt": 10000.0, "msg": "local mock"}
        path = "/api/v5/account/balance?ccy=USDT"
        ts = self._get_timestamp()
        sig = self._get_signature(ts, "GET", path)
        headers = self._get_headers(ts, sig)
        try:
            resp = requests.get(f"{self.BASE_URL}{path}", headers=headers, timeout=6)
            self._log_and_print_raw_resp(resp, "TEST BALANCE CONNECTION")
            if resp.status_code == 200:
                res_json = resp.json()
                if res_json.get("code") == "0" and "data" in res_json:
                    details = res_json["data"][0].get("details", [])
                    avail_usdt = 10000.0
                    for d in details:
                        if d.get("ccy") == "USDT":
                            avail_usdt = float(d.get("availBal", 10000.0))
                    return {"status": "success", "avail_usdt": avail_usdt, "raw": res_json["data"][0]}
                return {"status": "error", "msg": f"OKX [{res_json.get('code')}]: {res_json.get('msg')}"}
            return {"status": "error", "msg": f"HTTP {resp.status_code}"}
        except Exception as e:
            return {"status": "error", "msg": str(e)}

    def place_limit_order_with_tpsl(
        self,
        side: str,
        limit_price: float,
        size_contracts: int,
        leverage: float,
        take_profit_price: Optional[float] = None,
        stop_loss_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        side_clean = side.lower()
        if not self.api_key or not self.secret_key:
            return self._mock_paper_order_and_log(
                side_clean, limit_price, size_contracts, leverage, take_profit_price, stop_loss_price
            )

        path = "/api/v5/trade/order"
        # CRITICAL: SWAP hedge mode requires posSide
        pos_side = "long" if side_clean == "buy" else "short"
        order_payload: Dict[str, Any] = {
            "instId": self.inst_id,
            "tdMode": "cross",
            "side": side_clean,
            "ordType": "limit",
            "sz": str(int(size_contracts)),
            "px": f"{limit_price:.1f}",
            "posSide": pos_side,
        }

        algo_item: Dict[str, Any] = {}
        if take_profit_price and take_profit_price > 100.0:
            algo_item["tpTriggerPx"] = f"{take_profit_price:.1f}"
            algo_item["tpOrdPx"] = "-1"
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
            resp = requests.post(f"{self.BASE_URL}{path}", headers=headers, data=body_str, timeout=7)
            self._log_and_print_raw_resp(resp, "PLACE LIMIT ORDER WITH TP/SL")
            if resp.status_code == 200:
                res_json = resp.json()
                if res_json.get("code") == "0" and "data" in res_json:
                    data_item = res_json["data"][0]
                    if str(data_item.get("sCode", "0")) == "0":
                        ord_id = data_item.get("ordId", f"sim_{int(time.time())}")
                        return self._record_order_to_db_and_csv(
                            ord_id, side_clean, limit_price, size_contracts, leverage,
                            take_profit_price, stop_loss_price, "OKX order placed",
                        )
                    print(f"OKX subcode [{data_item.get('sCode')}]: {data_item.get('sMsg')}, fallback pure limit")
                return self._place_pure_limit_order_fallback(
                    side_clean, limit_price, size_contracts, leverage, take_profit_price, stop_loss_price
                )
            return {"status": "error", "msg": f"HTTP {resp.status_code}"}
        except Exception as e:
            return {"status": "error", "msg": str(e)}

    def _place_pure_limit_order_fallback(
        self, side, limit_price, size_contracts, leverage, tp_price, sl_price
    ) -> Dict[str, Any]:
        path = "/api/v5/trade/order"
        pos_side = "long" if str(side).lower() == "buy" else "short"
        order_payload = {
            "instId": self.inst_id,
            "tdMode": "cross",
            "side": side,
            "ordType": "limit",
            "sz": str(int(size_contracts)),
            "px": f"{limit_price:.1f}",
            "posSide": pos_side,
        }
        body_str = json.dumps(order_payload)
        ts = self._get_timestamp()
        sig = self._get_signature(ts, "POST", path, body=body_str)
        headers = self._get_headers(ts, sig)
        try:
            resp = requests.post(f"{self.BASE_URL}{path}", headers=headers, data=body_str, timeout=6)
            self._log_and_print_raw_resp(resp, "PLACE PURE MAKER LIMIT FALLBACK")
            if resp.status_code == 200:
                res_json = resp.json()
                if res_json.get("code") == "0" and "data" in res_json:
                    data_item = res_json["data"][0]
                    if str(data_item.get("sCode", "0")) == "0":
                        ord_id = data_item.get("ordId", f"sim_fb_{int(time.time())}")
                        return self._record_order_to_db_and_csv(
                            ord_id, side, limit_price, size_contracts, leverage,
                            tp_price, sl_price, "pure maker limit placed",
                        )
                return {
                    "status": "error",
                    "msg": f"OKX: {res_json.get('msg')} | {(res_json.get('data') or [{}])[0].get('sMsg', '')}",
                }
        except Exception:
            pass
        return {"status": "error", "msg": "order failed"}

    def _mock_paper_order_and_log(self, side, limit_price, size_contracts, leverage, tp_price, sl_price):
        ord_id = f"mock_ord_{int(time.time()*1000)}"
        return self._record_order_to_db_and_csv(
            ord_id, side, limit_price, size_contracts, leverage, tp_price, sl_price, "mock order"
        )

    def _record_order_to_db_and_csv(
        self, ord_id, side, limit_price, size_contracts, leverage, tp_price, sl_price, status
    ):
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
            "pnl": 0.0,
        }
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO paper_trading_orders "
                    "(ord_id, ts_created, symbol, side, leverage, contracts, limit_price, tp_price, sl_price, status, pnl) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        record["ord_id"], record["ts_created"], record["symbol"], record["side"],
                        record["leverage"], record["contracts"], record["limit_price"],
                        record["tp_price"], record["sl_price"], record["status"], record["pnl"],
                    ),
                )
                conn.commit()
        except Exception as e:
            print(f"[OKXPaperTrader] sql: {e}")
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
        return {"status": "success", "order_id": ord_id, "log": record, "msg": status}

    def execute_autonomous_step(
        self,
        pred_dir: str,
        last_close: float,
        avail_usdt: float = 10000.0,
        realized_vol: float = 0.002,
        confidence: float = 0.55,
        expected_move: float = None,
        funding_rate: float = 0.0001,
        maker_fee: float = 0.0002,
        slippage: float = 0.0002,
        skip_cost_check: bool = False,
    ) -> Dict[str, Any]:
        if pred_dir not in ["UP", "DOWN"]:
            return {"status": "skipped", "msg": "NEUTRAL - no trade"}

        conf = confidence / 100.0 if confidence and confidence > 1.0 else float(confidence or 0.55)
        exp = float(expected_move) if expected_move is not None else float(np.clip(realized_vol * 1.2, 0.0004, 0.004))
        cost = maker_fee + 0.0004 + 2.0 * slippage + abs(funding_rate) * (1.0 / 96.0)
        conf_scale = float(np.clip((conf - 0.40) / 0.45, 0.25, 1.15))
        adj_exp = abs(exp) * conf_scale
        threshold = cost * 1.25
        if not skip_cost_check and adj_exp < threshold:
            msg = (
                f"expected {adj_exp*10000:.1f}bps < cost gate {threshold*10000:.1f}bps; skip open"
            )
            print(f"[AutoTrader] cost filter: {msg}")
            return {"status": "skipped", "msg": msg}

        leverage = round(float(np.clip(0.012 / (realized_vol + 0.002) * 2.5, 2.0, 5.0)), 1)
        contract_val_btc = 0.01
        notional_usdt = max(avail_usdt * 0.20 * leverage, 100.0)
        size_contracts = max(int(notional_usdt / (last_close * contract_val_btc)), 1)

        if pred_dir == "UP":
            side = "buy"
            limit_px = round(last_close * 0.9998, 1)
            tp_px = round(limit_px * 1.006, 1)
            sl_px = round(limit_px * 0.997, 1)
        else:
            side = "sell"
            limit_px = round(last_close * 1.0002, 1)
            tp_px = round(limit_px * 0.994, 1)
            sl_px = round(limit_px * 1.003, 1)

        print(
            f"[AutoTrader] {side.upper()} size={size_contracts} lev={leverage}x px=${limit_px:,.2f}"
        )
        return self.place_limit_order_with_tpsl(
            side=side,
            limit_price=limit_px,
            size_contracts=size_contracts,
            leverage=leverage,
            take_profit_price=tp_px,
            stop_loss_price=sl_px,
        )

    def get_order_audit_logs(self, limit: int = 25) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        try:
            with sqlite3.connect(self.db_path) as conn:
                df = pd.read_sql_query(
                    "SELECT ts_created, ord_id, symbol, side, leverage, contracts, "
                    "limit_price, tp_price, sl_price, status FROM paper_trading_orders "
                    "ORDER BY ts_created DESC LIMIT ?",
                    conn,
                    params=(limit,),
                )
            return df
        except Exception as e:
            print(f"[OKXPaperTrader] query: {e}")
            return pd.DataFrame()
