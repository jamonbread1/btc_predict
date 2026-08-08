"""
BTC 5m 量化终端 V2 — FastAPI + 中文前端。
启动: uvicorn src.web.app:app --host 0.0.0.0 --port 8501
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.config import get_config
from src.core.signal_engine import SignalDecision, SignalEngine

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

app = FastAPI(title="BTC 5m 量化 V2", version="2.0.1")
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

_CACHE: Dict[str, Any] = {"df": None, "ts": 0.0, "last_signal": None}


class PredictBody(BaseModel):
    min_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    cost_buffer: Optional[float] = Field(default=None, ge=1.0, le=5.0)


def _signal_engine(
    min_confidence: Optional[float] = None,
    cost_buffer: Optional[float] = None,
) -> SignalEngine:
    cfg = get_config()
    sig = cfg.get_section("signal")
    bt = cfg.get_section("backtest")
    return SignalEngine(
        min_confidence=float(
            min_confidence if min_confidence is not None else sig.get("min_confidence", 0.50)
        ),
        maker_fee=float(bt.get("maker_fee_rate", 0.0002)),
        slippage=float(bt.get("slippage_rate", 0.0002)),
        cost_buffer=float(
            cost_buffer if cost_buffer is not None else sig.get("cost_buffer", 1.25)
        ),
        tp_pct=float(sig.get("tp_pct", 0.006)),
        sl_pct=float(sig.get("sl_pct", 0.003)),
        limit_offset=float(sig.get("limit_offset", 0.0002)),
        tick_size=float(bt.get("tick_size", 0.1)),
    )


def _load_bars(force: bool = False, max_bars: int = 500) -> pd.DataFrame:
    now = time.time()
    if not force and _CACHE["df"] is not None and now - _CACHE["ts"] < 30:
        return _CACHE["df"]
    try:
        from src.data.live_fetcher import LiveCandleFetcher

        df = LiveCandleFetcher().update_and_merge_to_local()
    except Exception:
        from src.data.loader import DataLoader

        df = DataLoader().load()
    if df is not None and not df.empty:
        _CACHE["df"] = df.tail(max_bars).reset_index(drop=True)
        _CACHE["ts"] = now
    return _CACHE["df"] if _CACHE["df"] is not None else pd.DataFrame()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return TEMPLATES.TemplateResponse(
        "index.html",
        {"request": request, "title": "BTC 5m 量化终端 V2"},
    )


@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "2.0.1", "ui": "fastapi", "model": "lightgbm"}


@app.get("/api/config")
async def api_config():
    cfg = get_config()
    return {
        "signal": cfg.get_section("signal"),
        "backtest": {
            k: cfg.get_section("backtest").get(k)
            for k in ("maker_fee_rate", "slippage_rate", "tick_size", "leverage")
        },
        "data": {
            "symbol": cfg.get("data", "target_symbol", default="BTC-USDT-SWAP"),
            "timeframe": cfg.get("data", "main_timeframe", default="5m"),
        },
    }


@app.get("/api/bars")
async def api_bars(limit: int = 180, force: int = 0):
    limit = max(30, min(int(limit), 500))
    df = _load_bars(force=bool(force), max_bars=max(limit, 500))
    if df is None or df.empty:
        return JSONResponse({"ok": False, "msg": "暂无行情，请先同步", "bars": []})
    tail = df.tail(limit).copy()
    if "timestamp" in tail.columns and len(tail) > 2:
        ts = pd.to_datetime(tail["timestamp"])
        delta = ts.diff().dt.total_seconds().fillna(300)
        breaks = (delta > 20 * 60).to_numpy().nonzero()[0]
        if len(breaks):
            tail = tail.iloc[int(breaks[-1]) :]
    rows = [
        {
            "t": str(r["timestamp"]),
            "o": float(r["open"]),
            "h": float(r["high"]),
            "l": float(r["low"]),
            "c": float(r["close"]),
            "v": float(r.get("volume", 0) or 0),
        }
        for _, r in tail.iterrows()
    ]
    return {"ok": True, "n": len(rows), "last": rows[-1] if rows else {}, "bars": rows}


@app.post("/api/predict")
async def api_predict(body: Optional[PredictBody] = None):
    df = _load_bars(force=False)
    if df is None or len(df) < 50:
        return {"ok": False, "msg": "历史不足，请先同步行情"}

    last_close = float(df.iloc[-1]["close"])
    rv = float(df["close"].pct_change().tail(12).std() or 0.002)
    proba = {"UP": 0.34, "DOWN": 0.33, "NEUTRAL": 0.33}
    model_note = "未加载模型，使用中性先验"

    try:
        from src.features.pipeline import FeaturePipeline
        from src.models.lightgbm_model import LightGBMClassifier

        model_path = Path("models_saved/lightgbm_v2.joblib")
        if model_path.exists():
            model = LightGBMClassifier.load(model_path)
            feats = FeaturePipeline().build(df.tail(200), with_target=False)
            if not feats.empty:
                proba = model.predict_dir_proba(feats.tail(1))
                model_note = "LightGBM V2 已加载"
    except Exception as e:
        model_note = f"推理降级: {e}"

    body = body or PredictBody()
    engine = _signal_engine(
        min_confidence=body.min_confidence,
        cost_buffer=body.cost_buffer,
    )
    decision = engine.decide(proba, last_close=last_close, realized_vol=rv)
    _CACHE["last_signal"] = decision
    return {
        "ok": True,
        "model_note": model_note,
        "price": last_close,
        "proba": proba,
        "signal": decision.to_dict(),
        "ts": datetime.now().isoformat(),
    }


@app.post("/api/order/test")
async def api_order_test():
    decision = _CACHE.get("last_signal")
    if decision is None:
        pred = await api_predict(PredictBody())
        if not pred.get("ok"):
            return pred
        decision = SignalDecision(**pred["signal"])
    if decision.action == "SKIP":
        return {"ok": False, "msg": decision.reason, "signal": decision.to_dict()}
    try:
        from src.trading.okx_trader import OKXPaperTrader

        trader = OKXPaperTrader(simulated=True)
        res = trader.place_limit_with_tpsl(
            side=decision.side,
            limit_price=decision.limit_price,
            size_contracts=1,
            take_profit=decision.take_profit,
            stop_loss=decision.stop_loss,
        )
        return {
            "ok": res.get("status") in ("success", "dry_run"),
            "result": res,
            "signal": decision.to_dict(),
        }
    except Exception as e:
        return {"ok": False, "msg": str(e), "signal": decision.to_dict()}


@app.get("/api/meta")
async def api_meta():
    db = Path("okx_history/bars.db")
    msg = "未检测到 bars.db"
    if db.exists():
        try:
            import sqlite3

            with sqlite3.connect(db) as conn:
                row = conn.execute(
                    "SELECT n_bars, ts_min, ts_max FROM meta WHERE symbol='BTC-USDT-SWAP' AND bar='5m'"
                ).fetchone()
            if row:
                msg = f"{int(row[0]):,} 根 · {row[1]} → {row[2]}"
        except Exception as e:
            msg = str(e)
    return {
        "db": msg,
        "cache_age_sec": time.time() - float(_CACHE["ts"] or 0),
        "has_signal": _CACHE.get("last_signal") is not None,
    }
