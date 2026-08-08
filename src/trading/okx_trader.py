import time
import json
import base64
import hmac
import requests
from src.utils.db import connect as db_connect
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from datetime import datetime, timezone
from pathlib import Path


class OKXPaperTrader:
    """OKX v5 simulated paper trader. Requires posSide for SWAP.

    执行参数（置信度门槛/冷却/限频/杠杆/TP-SL 等）统一读 config.yaml
    paper_trading 段；方法级参数仅在显式传入时覆盖配置。
    """

    BASE_URL = "https://www.okx.com"
    #: 配置缺项时的兜底值（与 config.yaml paper_trading 段保持一致）
    PT_DEFAULTS: Dict[str, Any] = {
        "min_confidence": 0.58, "min_prob_gap": 0.12, "cooldown_seconds": 900,
        "require_confirm_bars": 2, "max_trades_per_hour": 4,
        "avail_usdt": 10000.0, "notional_ratio": 0.20,
        "leverage_risk_target": 0.012, "leverage_rv_floor": 0.002,
        "leverage_mult": 2.5, "leverage_min": 2.0, "leverage_max": 5.0,
        "tp_pct": 0.006, "sl_pct": 0.003, "limit_offset_pct": 0.0002,
        "max_daily_loss_pct": 0.05, "max_total_drawdown_pct": 0.10,
        "guard_max_hold_bars": 288, "ranging_filter": True,
        "ranging_lookback_bars": 96, "ranging_rv_abs_floor": 0.00012,
    }

    def __init__(
        self,
        api_key: str = "",
        secret_key: str = "",
        passphrase: str = "",
        inst_id: str = "BTC-USDT-SWAP",
        db_path: str = "okx_history/bars.db",
        config=None,
    ):
        from src.config import get_config
        from src.utils.paths import processed_dir
        self.api_key = self._clean_ascii(api_key)
        self.secret_key = self._clean_ascii(secret_key)
        self.passphrase = self._clean_ascii(passphrase)
        self.inst_id = inst_id
        self.db_path = Path(db_path)
        self.config = config or get_config()
        self.csv_log_path = processed_dir(self.config) / "paper_trading_history.csv"
        self.trade_logs: List[Dict[str, Any]] = []
        self._last_signal_dir: str = ""
        self._last_signal_count: int = 0
        self._last_trade_ts: float = 0.0
        self._trades_this_hour: list = []
        self.last_raw_response: str = ""
        self._pnl_cache: tuple = (0.0, None)   # (ts, result) 风控估算 20s 缓存
        pt_cfg = dict(self.PT_DEFAULTS)
        pt_cfg.update(self.config.get_section("paper_trading") or {})
        self.pt = pt_cfg
        self._ensure_orders_table()

    def _pt(self, key: str, override=None):
        """方法参数显式传入时用参数，否则用配置。"""
        return override if override is not None else self.pt.get(key, self.PT_DEFAULTS.get(key))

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
            with db_connect(self.db_path) as conn:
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
            resp = requests.get(f"{self.BASE_URL}{path}", headers=headers, timeout=8)
            self._log_and_print_raw_resp(resp, "BALANCE")
            if resp.status_code == 200:
                body = resp.json()
                if body.get("code") == "0":
                    details = body.get("data", [{}])[0].get("details", [])
                    for d in details:
                        if d.get("ccy") == "USDT":
                            return {"status": "success", "avail_usdt": float(d.get("availBal", 0)), "msg": "ok"}
                    return {"status": "success", "avail_usdt": 0.0, "msg": "no USDT detail"}
                return {"status": "error", "msg": body.get("msg", "api error")}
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
                            ord_id, side, limit_price, size_contracts, leverage, tp_price, sl_price, "fallback limit",
                        )
            return {"status": "error", "msg": "fallback failed"}
        except Exception as e:
            return {"status": "error", "msg": str(e)}

    def _mock_paper_order_and_log(
        self, side, limit_price, size_contracts, leverage, tp_price, sl_price
    ) -> Dict[str, Any]:
        ord_id = f"mock_{int(time.time())}"
        return self._record_order_to_db_and_csv(
            ord_id, side, limit_price, size_contracts, leverage, tp_price, sl_price, "mock paper order",
        )

    def _record_order_to_db_and_csv(
        self, ord_id, side, limit_price, size_contracts, leverage, tp_price, sl_price, status
    ) -> Dict[str, Any]:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        record = {
            "ord_id": ord_id, "ts_created": ts, "symbol": self.inst_id, "side": side,
            "leverage": leverage, "contracts": size_contracts, "limit_price": limit_price,
            "tp_price": tp_price or 0, "sl_price": sl_price or 0, "status": status, "pnl": 0.0,
        }
        try:
            with db_connect(self.db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO paper_trading_orders VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (ord_id, ts, self.inst_id, side, leverage, size_contracts, limit_price,
                     tp_price or 0, sl_price or 0, status, 0.0),
                )
                conn.commit()
        except Exception as e:
            print(f"[OKXPaperTrader] db record: {e}")
        try:
            self.csv_log_path.parent.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame([record])
            if self.csv_log_path.exists():
                df.to_csv(self.csv_log_path, mode="a", header=False, index=False)
            else:
                df.to_csv(self.csv_log_path, index=False)
        except Exception:
            pass
        self.trade_logs.append(record)
        return {"status": "success", "order_id": ord_id, "log": record, "msg": status}

    # ------------------------------------------------------------- 风控护栏
    @property
    def _halt_path(self) -> Path:
        return self.db_path.parent / "paper_halt.json"

    def _load_halt(self) -> Dict[str, Any]:
        try:
            if self._halt_path.exists():
                d = json.loads(self._halt_path.read_text(encoding="utf-8"))
                return d if isinstance(d, dict) else {}
        except Exception:
            pass
        return {}

    def _persist_halt(self, info: Dict[str, Any]) -> None:
        try:
            tmp = self._halt_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._halt_path)
        except Exception as e:
            print(f"[OKXPaperTrader] halt persist: {e}")

    def reset_halt(self) -> Dict[str, Any]:
        old = self._load_halt()
        try:
            self._halt_path.unlink(missing_ok=True)
        except Exception:
            pass
        return {"status": "ok", "cleared": old}

    def _estimate_pnl_series(self) -> Dict[str, Any]:
        """本地估算：按订单 TP/SL 在历史 K 线上模拟了结（同根双触发取最坏，超期按收盘平），
        扣近似费用后得到权益轨迹 → 当日 PnL / 总回撤。无离场回报的本地口径，标注为估算。"""
        now = float(time.time())
        if self._pnl_cache[1] is not None and now - self._pnl_cache[0] < 20.0:
            return self._pnl_cache[1]
        res: Dict[str, Any] = {"resolved": 0, "cum_pnl": 0.0, "today_pnl": 0.0,
                               "equity": float(self.pt.get("avail_usdt", 10000.0)),
                               "peak": float(self.pt.get("avail_usdt", 10000.0)),
                               "drawdown_pct": 0.0}
        try:
            if not self.db_path.exists():
                self._pnl_cache = (now, res)
                return res
            with db_connect(self.db_path, timeout=10.0) as conn:
                orders = pd.read_sql_query(
                    "SELECT side, contracts, limit_price, tp_price, sl_price, ts_created "
                    "FROM paper_trading_orders ORDER BY ts_created ASC", conn)
                bars = pd.read_sql_query(
                    "SELECT ts, high, low, close FROM ohlcv WHERE symbol=? AND bar='5m' "
                    "ORDER BY ts ASC", conn, params=(self.inst_id,))
            if orders.empty or bars.empty:
                self._pnl_cache = (now, res)
                return res
            base = float(self.pt.get("avail_usdt", 10000.0)) or 10000.0
            max_hold = int(self.pt.get("guard_max_hold_bars", 288))
            resolved = []
            for _, o in orders.iterrows():
                try:
                    lim = float(o["limit_price"]); tp = float(o["tp_price"]); sl = float(o["sl_price"])
                    if lim <= 100.0 or tp <= 100.0 or sl <= 100.0:
                        continue
                    is_long = str(o["side"]).lower() == "buy"
                    o_ts = int(pd.Timestamp(o["ts_created"]).timestamp())
                    fwd = bars[bars["ts"] > o_ts].head(max_hold)
                    if fwd.empty:
                        continue
                    exit_px = float(fwd["close"].iloc[-1])
                    exit_ts = int(fwd["ts"].iloc[-1])
                    for b in fwd.itertuples():
                        hi, lo = float(b.high), float(b.low)
                        if is_long:
                            if lo <= sl:
                                exit_px, exit_ts = sl, int(b.ts); break
                            if hi >= tp:
                                exit_px, exit_ts = tp, int(b.ts); break
                        else:
                            if hi >= sl:
                                exit_px, exit_ts = sl, int(b.ts); break
                            if lo <= tp:
                                exit_px, exit_ts = tp, int(b.ts); break
                    size_btc = float(o["contracts"]) * 0.01
                    gross = size_btc * (exit_px - lim) * (1.0 if is_long else -1.0)
                    fees = size_btc * (lim + exit_px) * 0.0005
                    resolved.append((exit_ts, gross - fees))
                except Exception:
                    continue
            if resolved:
                resolved.sort(key=lambda x: x[0])
                today0 = int(datetime.now(timezone.utc).replace(hour=0, minute=0, second=0,
                                                                microsecond=0).timestamp())
                equity = base
                peak = base
                dd = 0.0
                today_pnl = 0.0
                for ts_, pnl in resolved:
                    equity += pnl
                    peak = max(peak, equity)
                    if peak > 0:
                        dd = max(dd, (peak - equity) / peak)
                    if ts_ >= today0:
                        today_pnl += pnl
                res.update({
                    "resolved": len(resolved), "cum_pnl": round(equity - base, 2),
                    "today_pnl": round(today_pnl, 2), "equity": round(equity, 2),
                    "peak": round(peak, 2), "drawdown_pct": round(dd, 4), "base": base,
                })
        except Exception as e:
            print(f"[OKXPaperTrader] pnl estimate: {e}")
        self._pnl_cache = (now, res)
        return res

    def _is_ranging_market(self) -> bool:
        """震荡市判定：当前布林宽处于近端低位分位且均线发散不足 → 视为震荡。"""
        lookback = int(self.pt.get("ranging_lookback_bars", 96))
        try:
            if not self.db_path.exists():
                return False
            with db_connect(self.db_path, timeout=5.0) as conn:
                df = pd.read_sql_query(
                    "SELECT close FROM ohlcv WHERE symbol=? AND bar='5m' "
                    "ORDER BY ts DESC LIMIT ?", conn, params=(self.inst_id, lookback + 40))
            if df.empty or len(df) < 60:
                return False
            close = df["close"].astype(float).iloc[::-1].reset_index(drop=True)
            ema10 = close.ewm(span=10, adjust=False).mean()
            ema50 = close.ewm(span=50, adjust=False).mean()
            trend = abs(float(ema10.iloc[-1] - ema50.iloc[-1])) / (float(ema50.iloc[-1]) + 1e-9)
            if trend >= 0.0006:
                return False
            # 波动收缩：绝对地板或相对近端基线压缩（BTC 5m rv 常态 ~3e-4 以上）
            rv = close.pct_change().rolling(48).std().dropna()
            if len(rv) < 40:
                return False
            rv_now = float(rv.iloc[-1])
            rv_floor_abs = float(self.pt.get("ranging_rv_abs_floor", 0.00012))
            rv_base = float(rv.tail(max(lookback * 3, 96)).median())
            return bool(rv_now <= rv_floor_abs or rv_now <= rv_base * 0.75)
        except Exception:
            return False

    def guard_status(self) -> Dict[str, Any]:
        """风控状态快照（UI/API 展示用，轻量带缓存）。"""
        halt = self._load_halt()
        est = dict(self._estimate_pnl_series())
        est["halted"] = bool(halt.get("halted", False))
        est["halt_reason"] = halt.get("reason", "")
        est["ranging"] = self._is_ranging_market()
        est["max_daily_loss_pct"] = float(self.pt.get("max_daily_loss_pct", 0.05))
        est["max_total_drawdown_pct"] = float(self.pt.get("max_total_drawdown_pct", 0.10))
        return est

    def _guard_check(self) -> Dict[str, Any]:
        """硬护栏：停机状态 / 日内亏损熔断 / 总回撤停机。返回 blocked=False 即放行。"""
        halt = self._load_halt()
        if halt.get("halted"):
            return {"blocked": True, "kind": "halt",
                    "msg": f"总回撤停机中（{halt.get('reason', '')}），需在模拟盘页手动解除"}
        est = self._estimate_pnl_series()
        base = float(est.get("base") or self.pt.get("avail_usdt", 10000.0)) or 10000.0
        daily_cap = float(self.pt.get("max_daily_loss_pct", 0.05))
        if daily_cap > 0 and float(est.get("today_pnl", 0.0)) <= -daily_cap * base:
            return {"blocked": True, "kind": "daily_loss",
                    "msg": f"日内估算亏损 {est.get('today_pnl', 0.0):.2f} ≤ -{daily_cap*100:.0f}% 本金，熔断"}
        dd_cap = float(self.pt.get("max_total_drawdown_pct", 0.10))
        if dd_cap > 0 and float(est.get("drawdown_pct", 0.0)) >= dd_cap:
            reason = f"估算权益回撤 {est.get('drawdown_pct', 0.0)*100:.1f}% ≥ {dd_cap*100:.0f}%"
            self._persist_halt({"halted": True, "reason": reason,
                                "halted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
            return {"blocked": True, "kind": "drawdown_halt",
                    "msg": f"总回撤停机已触发：{reason}"}
        return {"blocked": False}

    def execute_autonomous_step(
        self,
        pred_dir: str,
        last_close: float,
        avail_usdt: float = None,
        realized_vol: float = 0.002,
        confidence: float = 0.55,
        expected_move: float = None,
        funding_rate: float = 0.0001,
        maker_fee: float = 0.0002,
        slippage: float = 0.0002,
        skip_cost_check: bool = False,
        skip_signal_filters: bool = False,
        min_confidence: float = None,
        cooldown_seconds: float = None,
        max_trades_per_hour: int = None,
        require_confirm: int = None,
    ) -> Dict[str, Any]:
        """严格过滤：置信度/连续确认/冷却/小时限频/成本覆盖。
        门槛参数不传时读 config.yaml paper_trading 段。
        （prob_gap 过滤在 SignalEngine 方向决策层统一做，不在此重复）。"""
        avail_usdt = float(self._pt("avail_usdt", avail_usdt))
        min_confidence = float(self._pt("min_confidence", min_confidence))
        cooldown_seconds = float(self._pt("cooldown_seconds", cooldown_seconds))
        max_trades_per_hour = int(self._pt("max_trades_per_hour", max_trades_per_hour))
        require_confirm = int(self._pt("require_confirm_bars", require_confirm))

        if pred_dir not in ["UP", "DOWN"]:
            self._last_signal_dir = "NEUTRAL"
            self._last_signal_count = 0
            return {"status": "skipped", "msg": "震荡 NEUTRAL，拒绝开仓"}

        # 硬护栏（停机/日内熔断/总回撤）：不可被 skip_* 参数绕过
        g = self._guard_check()
        if g.get("blocked"):
            print(f"[AutoTrader] 风控拦截: {g['msg']}")
            return {"status": "blocked", "msg": g["msg"], "guard": g}

        conf = confidence / 100.0 if confidence and confidence > 1.0 else float(confidence or 0.55)
        now = float(time.time())

        if not skip_signal_filters:
            if bool(self.pt.get("ranging_filter", True)) and self._is_ranging_market():
                msg = "震荡市（布林宽低位 + 均线发散不足），过滤开仓"
                print(f"[AutoTrader] {msg}")
                return {"status": "skipped", "msg": msg}
            if conf < float(min_confidence):
                msg = f"置信度 {conf*100:.1f}% < 门槛 {float(min_confidence)*100:.0f}%，跳过"
                print(f"[AutoTrader] {msg}")
                return {"status": "skipped", "msg": msg}
            if pred_dir == self._last_signal_dir:
                self._last_signal_count += 1
            else:
                self._last_signal_dir = pred_dir
                self._last_signal_count = 1
            if self._last_signal_count < int(require_confirm):
                msg = f"方向 {pred_dir} 连续确认 {self._last_signal_count}/{int(require_confirm)}，等待下一根"
                print(f"[AutoTrader] {msg}")
                return {"status": "skipped", "msg": msg}
            if self._last_trade_ts and (now - self._last_trade_ts) < float(cooldown_seconds):
                left = int(float(cooldown_seconds) - (now - self._last_trade_ts))
                msg = f"冷却中，剩余约 {left}s，跳过"
                print(f"[AutoTrader] {msg}")
                return {"status": "skipped", "msg": msg}
            self._trades_this_hour = [t for t in self._trades_this_hour if now - t < 3600.0]
            if len(self._trades_this_hour) >= int(max_trades_per_hour):
                msg = f"本小时已达 {max_trades_per_hour} 笔上限，跳过"
                print(f"[AutoTrader] {msg}")
                return {"status": "skipped", "msg": msg}

        exp = float(expected_move) if expected_move is not None else float(np.clip(realized_vol * 1.2, 0.0004, 0.004))
        cost = maker_fee + 0.0004 + 2.0 * slippage + abs(funding_rate) * (1.0 / 96.0)
        conf_scale = float(np.clip((conf - 0.40) / 0.45, 0.25, 1.15))
        adj_exp = abs(exp) * conf_scale
        threshold = cost * 1.25
        if not skip_cost_check and adj_exp < threshold:
            msg = (
                f"预期收益 {adj_exp*10000:.1f}bps 不足以覆盖手续费/滑点/资金费"
                f"（门槛 {threshold*10000:.1f}bps），跳过开仓"
            )
            print(f"[AutoTrader] 成本过滤: {msg}")
            return {"status": "skipped", "msg": msg}

        # 杠杆/仓位/TP-SL/限价偏移全部来自 paper_trading 配置
        risk_target = float(self.pt["leverage_risk_target"])
        rv_floor = float(self.pt["leverage_rv_floor"])
        leverage = round(float(np.clip(
            risk_target / (realized_vol + rv_floor) * float(self.pt["leverage_mult"]),
            float(self.pt["leverage_min"]),
            float(self.pt["leverage_max"]),
        )), 1)
        contract_val_btc = 0.01
        notional_usdt = max(avail_usdt * float(self.pt["notional_ratio"]) * leverage, 100.0)
        size_contracts = max(int(notional_usdt / (last_close * contract_val_btc)), 1)

        off = float(self.pt["limit_offset_pct"])
        tp_pct = float(self.pt["tp_pct"])
        sl_pct = float(self.pt["sl_pct"])
        if pred_dir == "UP":
            side = "buy"
            limit_px = round(last_close * (1.0 - off), 1)
            tp_px = round(limit_px * (1.0 + tp_pct), 1)
            sl_px = round(limit_px * (1.0 - sl_pct), 1)
        else:
            side = "sell"
            limit_px = round(last_close * (1.0 + off), 1)
            tp_px = round(limit_px * (1.0 - tp_pct), 1)
            sl_px = round(limit_px * (1.0 + sl_pct), 1)

        print(f"[AutoTrader] {side.upper()} size={size_contracts} lev={leverage}x px=${limit_px:,.2f}")
        result = self.place_limit_order_with_tpsl(
            side=side,
            limit_price=limit_px,
            size_contracts=size_contracts,
            leverage=leverage,
            take_profit_price=tp_px,
            stop_loss_price=sl_px,
        )
        if isinstance(result, dict) and result.get("status") == "success":
            self._last_trade_ts = float(time.time())
            self._trades_this_hour.append(self._last_trade_ts)
            self._last_signal_count = 0
        return result

    def get_order_audit_logs(self, limit: int = 25) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        try:
            with db_connect(self.db_path) as conn:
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
