"""
BTC 5m 量化终端 V2 — FastAPI + 中文前端。
启动: uvicorn src.web.app:app --host 0.0.0.0 --port 8501
"""
from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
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

app = FastAPI(title="BTC 5m 量化 V2", version="2.1.0")
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

_CACHE: Dict[str, Any] = {
    "df": None,
    "ts": 0.0,
    "last_signal": None,
    "last_backtest": None,
    "last_train": None,
}


class PredictBody(BaseModel):
    min_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    cost_buffer: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    model_name: Optional[str] = None
    horizon: int = Field(default=1, ge=1, le=24)


class TrainBody(BaseModel):
    model_name: str = "lightgbm_v2"
    note: str = ""
    n_estimators: int = 400
    learning_rate: float = 0.05
    max_depth: int = 5
    num_leaves: int = 24
    min_child_samples: int = 60
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    max_bars: int = 20000
    set_active: bool = True


class BacktestBody(BaseModel):
    model_name: Optional[str] = None
    min_confidence: float = 0.50
    cost_buffer: float = 1.25
    tp_pct: float = 0.006
    sl_pct: float = 0.003
    initial_capital: float = 10000.0
    leverage: float = 2.0
    position_pct: float = 0.10
    max_bars: int = 5000
    maker_fee_rate: float = 0.0002
    slippage_rate: float = 0.0002


class SettingsBody(BaseModel):
    signal: Optional[Dict[str, Any]] = None
    backtest: Optional[Dict[str, Any]] = None
    train: Optional[Dict[str, Any]] = None
    live: Optional[Dict[str, Any]] = None


class ActiveModelBody(BaseModel):
    name: str


def _signal_engine(
    min_confidence: Optional[float] = None,
    cost_buffer: Optional[float] = None,
    tp_pct: Optional[float] = None,
    sl_pct: Optional[float] = None,
    maker_fee: Optional[float] = None,
    slippage: Optional[float] = None,
) -> SignalEngine:
    cfg = get_config()
    sig = cfg.get_section("signal")
    bt = cfg.get_section("backtest")
    return SignalEngine(
        min_confidence=float(min_confidence if min_confidence is not None else sig.get("min_confidence", 0.50)),
        maker_fee=float(maker_fee if maker_fee is not None else bt.get("maker_fee_rate", 0.0002)),
        slippage=float(slippage if slippage is not None else bt.get("slippage_rate", 0.0002)),
        cost_buffer=float(cost_buffer if cost_buffer is not None else sig.get("cost_buffer", 1.25)),
        tp_pct=float(tp_pct if tp_pct is not None else sig.get("tp_pct", 0.006)),
        sl_pct=float(sl_pct if sl_pct is not None else sig.get("sl_pct", 0.003)),
        limit_offset=float(sig.get("limit_offset", 0.0002)),
        tick_size=float(bt.get("tick_size", 0.1)),
    )


def _load_bars(force: bool = False, max_bars: int = 500) -> pd.DataFrame:
    now = time.time()
    if not force and _CACHE["df"] is not None and now - _CACHE["ts"] < 30:
        df = _CACHE["df"]
        return df.tail(max_bars).reset_index(drop=True) if len(df) > max_bars else df
    try:
        from src.data.live_fetcher import LiveCandleFetcher
        df = LiveCandleFetcher().update_and_merge_to_local()
    except Exception:
        from src.data.loader import DataLoader
        df = DataLoader().load()
    if df is not None and not df.empty:
        _CACHE["df"] = df.reset_index(drop=True)
        _CACHE["ts"] = now
        return df.tail(max_bars).reset_index(drop=True)
    return pd.DataFrame()


def _load_all_from_db(max_bars: int = 20000) -> pd.DataFrame:
    from src.data.loader import DataLoader
    df = DataLoader().load()
    if df is None or df.empty:
        return _load_bars(force=True, max_bars=max_bars)
    return df.tail(max_bars).reset_index(drop=True)


def _safe_name(name: str) -> str:
    name = (name or "lightgbm_v2").strip()
    name = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]", "_", name)
    return name[:64] or "lightgbm_v2"


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    ctx = {"request": request, "title": "BTC 5m 量化终端 V2"}
    try:
        return TEMPLATES.TemplateResponse(request, "index.html", ctx)
    except TypeError:
        return TEMPLATES.TemplateResponse("index.html", ctx)


@app.get("/api/health")
async def health():
    return {"status": "ok", "version": "2.1.0", "ui": "fastapi", "model": "lightgbm"}


@app.get("/api/config")
async def api_config():
    cfg = get_config()
    return {
        "signal": cfg.get_section("signal"),
        "backtest": cfg.get_section("backtest"),
        "training": cfg.get_section("training"),
        "data": {
            "symbol": cfg.get("data", "target_symbol", default="BTC-USDT-SWAP"),
            "timeframe": cfg.get("data", "main_timeframe", default="5m"),
        },
    }


@app.get("/api/settings")
async def api_get_settings():
    from src.utils.settings_store import load_settings
    return {"ok": True, "settings": load_settings()}


@app.post("/api/settings")
async def api_save_settings(body: SettingsBody):
    from src.utils.settings_store import save_settings
    payload = {k: v for k, v in body.model_dump().items() if v is not None}
    saved = save_settings(payload)
    return {"ok": True, "settings": saved}


@app.get("/api/models")
async def api_list_models():
    from src.models.registry import get_active_model, list_models
    return {"ok": True, "models": list_models(), "active": get_active_model()}


@app.post("/api/models/active")
async def api_set_active(body: ActiveModelBody):
    from src.models.registry import set_active_model
    try:
        res = set_active_model(body.name)
        return {"ok": True, **res}
    except FileNotFoundError as e:
        return {"ok": False, "msg": str(e)}


@app.delete("/api/models/{name}")
async def api_delete_model(name: str):
    from src.models.registry import delete_model
    ok = delete_model(name)
    return {"ok": ok, "msg": "已删除" if ok else "未找到"}


@app.get("/api/bars")
async def api_bars(limit: int = 180, force: int = 0):
    limit = max(30, min(int(limit), 500))
    df = _load_bars(force=bool(force), max_bars=max(limit, 500))
    if df is None or df.empty:
        return JSONResponse({"ok": False, "msg": "暂无行情，请先同步", "bars": []})
    tail = df.tail(limit).copy()
    if "timestamp" in tail.columns and len(tail) > 60:
        ts = pd.to_datetime(tail["timestamp"], errors="coerce")
        delta = ts.diff().dt.total_seconds().fillna(300)
        breaks = (delta > 20 * 60).to_numpy().nonzero()[0]
        if len(breaks):
            cut = int(breaks[-1])
            if len(tail) - cut >= 60:
                tail = tail.iloc[cut:].copy()
    rows = []
    for _, r in tail.iterrows():
        ts = r["timestamp"]
        try:
            t_sec = int(pd.Timestamp(ts).timestamp())
        except Exception:
            t_sec = int(pd.to_datetime(ts, utc=True).timestamp())
        rows.append({
            "t": t_sec,
            "o": float(r["open"]),
            "h": float(r["high"]),
            "l": float(r["low"]),
            "c": float(r["close"]),
            "v": float(r.get("volume", 0) or 0),
        })
    return {"ok": True, "n": len(rows), "last": rows[-1] if rows else {}, "bars": rows}


@app.post("/api/predict")
async def api_predict(body: Optional[PredictBody] = None):
    df = _load_bars(force=False)
    if df is None or len(df) < 50:
        return {"ok": False, "msg": "历史不足，请先同步行情"}
    body = body or PredictBody()
    last_close = float(df.iloc[-1]["close"])
    rv = float(df["close"].pct_change().tail(12).std() or 0.002)
    proba = {"UP": 0.34, "DOWN": 0.33, "NEUTRAL": 0.33}
    model_note = "未加载模型，使用中性先验"
    used_model = None
    try:
        from src.features.pipeline import FeaturePipeline
        from src.models.lightgbm_model import LightGBMClassifier
        from src.models.registry import resolve_model_path
        model_path = resolve_model_path(body.model_name)
        if model_path and model_path.exists():
            model = LightGBMClassifier.load(model_path)
            feats = FeaturePipeline().build(df.tail(200), with_target=False)
            if not feats.empty:
                proba = model.predict_dir_proba(feats.tail(1))
                model_note = f"已加载 {model_path.stem}"
                used_model = model_path.stem
    except Exception as e:
        model_note = f"推理降级: {e}"
    engine = _signal_engine(min_confidence=body.min_confidence, cost_buffer=body.cost_buffer)
    decision = engine.decide(proba, last_close=last_close, realized_vol=rv)
    _CACHE["last_signal"] = decision
    horizon = max(1, min(int(body.horizon or 1), 24))
    path = []
    for i in range(horizon):
        d = engine.decide(proba, last_close=last_close, realized_vol=rv)
        path.append({"step": i + 1, "action": d.action, "pred_dir": d.pred_dir, "confidence": d.confidence, "proba": dict(proba)})
    return {"ok": True, "model_note": model_note, "model_name": used_model, "price": last_close, "proba": proba, "signal": decision.to_dict(), "horizon": horizon, "path": path, "ts": datetime.now().isoformat()}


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
        res = trader.place_limit_with_tpsl(side=decision.side, limit_price=decision.limit_price, size_contracts=1, take_profit=decision.take_profit, stop_loss=decision.stop_loss)
        return {"ok": res.get("status") in ("success", "dry_run"), "result": res, "signal": decision.to_dict()}
    except Exception as e:
        return {"ok": False, "msg": str(e), "signal": decision.to_dict()}


@app.post("/api/train")
async def api_train(body: TrainBody):
    t0 = time.time()
    name = _safe_name(body.model_name)
    df = _load_all_from_db(max_bars=max(500, body.max_bars))
    if df is None or len(df) < 300:
        return {"ok": False, "msg": f"训练数据不足（当前 {0 if df is None else len(df)} 根），请先同步更多行情"}
    from src.features.pipeline import FeaturePipeline
    from src.models.lightgbm_model import LightGBMClassifier
    from src.models.registry import save_meta, set_active_model
    feat = FeaturePipeline().build(df, with_target=True).dropna(subset=["target"])
    if len(feat) < 200:
        return {"ok": False, "msg": f"有效标签样本不足: {len(feat)}"}
    n = len(feat)
    i_train = int(n * body.train_ratio)
    i_val = int(n * (body.train_ratio + body.val_ratio))
    i_train = max(50, min(i_train, n - 40))
    i_val = max(i_train + 20, min(i_val, n - 10))
    train, val, test = feat.iloc[:i_train], feat.iloc[i_train:i_val], feat.iloc[i_val:]
    y_tr = train["target"].astype(int)
    y_va = val["target"].astype(int)
    params = {"n_estimators": body.n_estimators, "learning_rate": body.learning_rate, "max_depth": body.max_depth, "num_leaves": body.num_leaves, "min_child_samples": body.min_child_samples, "random_state": 42, "n_jobs": -1, "verbosity": -1, "class_weight": "balanced"}
    model = LightGBMClassifier(params=params)
    model.fit(train, y_tr, val, y_va)
    def _acc(split_df: pd.DataFrame, y: pd.Series) -> float:
        if split_df.empty:
            return 0.0
        p = model.predict_proba(split_df)
        pred = model.classes_[np.argmax(p, axis=1)]
        return float((pred == y.values).mean())
    metrics = {"train_acc": round(_acc(train, y_tr), 4), "val_acc": round(_acc(val, y_va), 4), "test_acc": round(_acc(test, test["target"].astype(int)), 4) if len(test) else None, "n_train": len(train), "n_val": len(val), "n_test": len(test), "n_features": len(model.feature_names), "elapsed_sec": round(time.time() - t0, 2)}
    out = Path("models_saved") / f"{name}.joblib"
    model.save(out)
    save_meta(name, metrics=metrics, params=params, note=body.note)
    if body.set_active:
        set_active_model(name)
    result = {"ok": True, "name": name, "path": str(out), "metrics": metrics, "params": params, "active": body.set_active}
    _CACHE["last_train"] = result
    return result


@app.post("/api/backtest")
async def api_backtest(body: BacktestBody):
    t0 = time.time()
    df = _load_all_from_db(max_bars=max(200, body.max_bars))
    if df is None or len(df) < 100:
        return {"ok": False, "msg": "回测数据不足，请先同步行情"}
    from src.backtest.engine import BacktestEngine
    from src.features.pipeline import FeaturePipeline
    from src.models.lightgbm_model import LightGBMClassifier
    from src.models.registry import resolve_model_path
    model_path = resolve_model_path(body.model_name)
    model_note = "中性先验（无模型）"
    proba_rows: List[Dict[str, float]] = []
    df = df.reset_index(drop=True)
    feat = FeaturePipeline().build(df, with_target=False).reset_index(drop=True)
    if model_path and model_path.exists() and not feat.empty:
        try:
            model = LightGBMClassifier.load(model_path)
            valid_mask = feat.notna().all(axis=1)
            proba_rows = [{"UP": 0.34, "DOWN": 0.33, "NEUTRAL": 0.33} for _ in range(len(df))]
            if valid_mask.any():
                valid = feat.loc[valid_mask]
                batch = model.predict_dir_proba_batch(valid)
                for i, idx in enumerate(valid.index):
                    proba_rows[int(idx)] = batch[i]
            model_note = f"模型 {model_path.stem}"
        except Exception as e:
            model_note = f"模型加载失败，使用中性: {e}"
            proba_rows = [{"UP": 0.34, "DOWN": 0.33, "NEUTRAL": 0.33} for _ in range(len(df))]
    else:
        proba_rows = [{"UP": 0.34, "DOWN": 0.33, "NEUTRAL": 0.33} for _ in range(len(df))]
    if "realized_vol" not in df.columns:
        df = df.copy()
        df["realized_vol"] = df["close"].pct_change().rolling(12).std()
    engine = _signal_engine(min_confidence=body.min_confidence, cost_buffer=body.cost_buffer, tp_pct=body.tp_pct, sl_pct=body.sl_pct, maker_fee=body.maker_fee_rate, slippage=body.slippage_rate)
    bt = BacktestEngine(signal=engine, initial_capital=body.initial_capital, fee=body.maker_fee_rate, slippage=body.slippage_rate, leverage=body.leverage, position_pct=body.position_pct)
    result = bt.run(df, proba_rows)
    out = result.to_dict()
    out.update({"ok": True, "model_note": model_note, "model_name": body.model_name or (model_path.stem if model_path else None), "n_bars": len(df), "elapsed_sec": round(time.time() - t0, 2), "params": body.model_dump()})
    _CACHE["last_backtest"] = out
    return out


@app.get("/api/backtest/last")
async def api_backtest_last():
    last = _CACHE.get("last_backtest")
    if not last:
        return {"ok": False, "msg": "尚无回测结果"}
    return last


@app.get("/api/meta")
async def api_meta():
    from src.models.registry import get_active_model
    from src.data.loader import DataLoader
    db = DataLoader().db_path
    msg = f"未检测到 bars.db（期望路径 {db}）"
    if db.exists():
        try:
            import sqlite3
            with sqlite3.connect(db) as conn:
                row = conn.execute("SELECT n_bars, ts_min, ts_max FROM meta WHERE symbol='BTC-USDT-SWAP' AND bar='5m'").fetchone()
            if row:
                msg = f"{int(row[0]):,} 根 · {row[1]} → {row[2]}"
        except Exception as e:
            msg = str(e)
    return {"db": msg, "cache_age_sec": time.time() - float(_CACHE["ts"] or 0), "has_signal": _CACHE.get("last_signal") is not None, "active_model": get_active_model()}
