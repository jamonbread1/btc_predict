"""实时界面 + 因子库 + Ensemble 训练（优先本地 okx_history）。"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from util.logging_setup import setup_logging
from util.cache import get_candles_cache, get_predict_disk_cache
from predict.dual_engine import DualEngineService

setup_logging()
logger = logging.getLogger("web")

app = FastAPI(title="BTC 预测工作台", version="0.8.1")

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

_service = DualEngineService()

_cache_lock = threading.Lock()
_predict_cache: Dict[str, Any] = {}
_predict_cache_ts: Dict[str, float] = {}
_CACHE_TTL = 8.0
_bg_stop = threading.Event()
_bg_thread: Optional[threading.Thread] = None

_mine_lock = threading.Lock()
_mine_state: Dict[str, Any] = {
    "running": False, "last_error": None, "last_result": None,
    "started_at": None, "finished_at": None,
}
_train_lock = threading.Lock()
_train_state: Dict[str, Any] = {
    "running": False, "last_error": None, "last_result": None,
    "started_at": None, "finished_at": None,
}
_validate_lock = threading.Lock()
_validate_state: Dict[str, Any] = {
    "running": False, "last_error": None, "last_result": None,
    "started_at": None, "finished_at": None,
}

_disk_pred = get_predict_disk_cache()


def _load_history_df(limit: int, prefer_bar: str = "5m"):
    """训练/挖掘：优先 okx_history，不足再 REST。"""
    from data.history_store import load_ohlcv, db_status

    st = db_status()
    df = None
    source = "none"
    if st.get("found"):
        # 5m 训练更稳；1m 因子挖掘也可以
        for bar in (prefer_bar, "1m", "5m"):
            df = load_ohlcv(symbol="BTC-USDT-SWAP", bar=bar, limit=limit)
            if df is not None and len(df) >= 200:
                source = f"okx_history:{bar}"
                break
            df = None
    if df is None or len(df) < 200:
        from factors.miner import FactorMiner
        df = FactorMiner(candle_limit=min(limit, 900)).fetch_history()
        source = "okx_api_1m"
    # 统一列名
    if "vol" not in df.columns and "volume" in df.columns:
        df = df.copy()
        df["vol"] = df["volume"]
    if "volume" not in df.columns and "vol" in df.columns:
        df = df.copy()
        df["volume"] = df["vol"]
    logger.info("history load source=%s n=%d", source, len(df))
    return df, source


def _run_predict_sync(period: str) -> Dict[str, Any]:
    return _service.run(period=period, include_taker=False)


def _bg_refresh_loop() -> None:
    periods = ["5m", "15m", "1h"]
    idx = 0
    while not _bg_stop.is_set():
        period = periods[idx % len(periods)]
        idx += 1
        try:
            data = _run_predict_sync(period)
            with _cache_lock:
                _predict_cache[period] = data
                _predict_cache_ts[period] = time.monotonic()
            _disk_pred.set(f"predict:{period}", data, ttl=30.0)
        except Exception as e:
            logger.warning("bg refresh %s failed: %s", period, e)
        _bg_stop.wait(4.0)


@app.on_event("startup")
def on_startup() -> None:
    global _bg_thread
    _bg_stop.clear()
    _bg_thread = threading.Thread(target=_bg_refresh_loop, name="predict-bg", daemon=True)
    _bg_thread.start()
    try:
        from data.history_store import db_status
        logger.info("history db status: %s", db_status())
    except Exception as e:
        logger.warning("history status: %s", e)
    logger.info("background predict refresher started")


@app.on_event("shutdown")
def on_shutdown() -> None:
    _bg_stop.set()
    if _bg_thread and _bg_thread.is_alive():
        _bg_thread.join(timeout=2.0)


def _render_index(request: Request):
    try:
        return templates.TemplateResponse(request, "index.html")
    except TypeError:
        return templates.TemplateResponse("index.html", {"request": request})


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return _render_index(request)


@app.get("/api/predict")
async def api_predict(period: str = Query("15m"), force: int = Query(0)):
    period = period if period in ("5m", "15m", "1h") else "15m"
    now = time.monotonic()
    if not force:
        with _cache_lock:
            ts = _predict_cache_ts.get(period, 0)
            if period in _predict_cache and (now - ts) < _CACHE_TTL:
                data = dict(_predict_cache[period])
                data["cached"] = True
                data["cache_age_sec"] = round(now - ts, 2)
                return JSONResponse(data)
        disk = _disk_pred.get(f"predict:{period}")
        if disk is not None:
            data = dict(disk)
            data["cached"] = True
            data["cache_source"] = "disk"
            return JSONResponse(data)
    try:
        data = await asyncio.to_thread(_run_predict_sync, period)
        with _cache_lock:
            _predict_cache[period] = data
            _predict_cache_ts[period] = time.monotonic()
        _disk_pred.set(f"predict:{period}", data, ttl=30.0)
        out = dict(data)
        out["cached"] = False
        return JSONResponse(out)
    except Exception as e:
        logger.exception("predict failed")
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


def _mine_worker(limit: int, min_ic: float, min_oos: float) -> None:
    try:
        from factors.miner import FactorMiner
        logger.info("mine start limit=%s", limit)
        df, source = _load_history_df(limit, prefer_bar="1m")
        miner = FactorMiner(
            min_abs_rank_ic=min_ic, min_oos_rank_ic=min_oos,
            max_factors=30, candle_limit=limit,
        )
        results = miner.mine(df=df)
        enabled = [r for r in results if r.get("enabled")]
        try:
            _service.reload_models()
        except Exception:
            pass
        with _mine_lock:
            _mine_state.update({
                "running": False, "last_error": None, "finished_at": time.time(),
                "last_result": {
                    "written": len(results), "enabled": len(enabled),
                    "source": source, "bars": len(df),
                    "top": [{"name": r["name"], "rank_ic": r.get("rank_ic"),
                             "oos_rank_ic": r.get("oos_rank_ic"),
                             "quality": r.get("quality")} for r in enabled[:12]],
                },
            })
        logger.info("mine done source=%s written=%d enabled=%d", source, len(results), len(enabled))
    except Exception as e:
        logger.exception("mine worker failed")
        with _mine_lock:
            _mine_state.update({"running": False, "last_error": str(e), "finished_at": time.time()})


@app.post("/api/factors/mine")
async def api_mine(
    limit: int = Query(2000, ge=100, le=20000),
    min_ic: float = Query(0.03, ge=0.005, le=0.2),
    min_oos: float = Query(0.02, ge=0.0, le=0.2),
):
    with _mine_lock:
        if _mine_state.get("running"):
            return JSONResponse({"ok": False, "error": "挖掘任务正在进行中"}, status_code=409)
        _mine_state.update({"running": True, "last_error": None, "started_at": time.time(), "finished_at": None})
    threading.Thread(target=_mine_worker, args=(limit, min_ic, min_oos), name="factor-miner", daemon=True).start()
    return JSONResponse({"ok": True, "message": "挖掘已在后台启动（优先本地库）"})


def _validate_worker(limit: int) -> None:
    try:
        from factors.validate import validate_registry
        df, source = _load_history_df(limit, prefer_bar="1m")
        result = validate_registry(df=df, candle_limit=limit)
        if isinstance(result, dict):
            result["source"] = source
        try:
            _service.reload_models()
        except Exception:
            pass
        with _validate_lock:
            _validate_state.update({
                "running": False,
                "last_error": None if result.get("ok") else result.get("error"),
                "finished_at": time.time(), "last_result": result,
            })
    except Exception as e:
        logger.exception("validate failed")
        with _validate_lock:
            _validate_state.update({"running": False, "last_error": str(e), "finished_at": time.time()})


@app.post("/api/factors/validate")
async def api_validate(limit: int = Query(2000, ge=100, le=20000)):
    with _validate_lock:
        if _validate_state.get("running"):
            return JSONResponse({"ok": False, "error": "验证进行中"}, status_code=409)
        _validate_state.update({"running": True, "last_error": None, "started_at": time.time(), "finished_at": None})
    threading.Thread(target=_validate_worker, args=(limit,), name="factor-validate", daemon=True).start()
    return JSONResponse({"ok": True, "message": "因子验证已启动"})


@app.get("/api/factors/status")
async def api_factors_status():
    with _mine_lock:
        mine = dict(_mine_state)
    with _validate_lock:
        validate = dict(_validate_state)
    try:
        from factors.registry import FactorRegistry
        summary = FactorRegistry().summary()
        enabled = FactorRegistry().list_enabled()
    except Exception as e:
        summary, enabled = {"error": str(e)}, []
    return JSONResponse({
        "ok": True, "mine": mine, "validate": validate,
        "registry": summary,
        "enabled_factors": [
            {"name": x.get("name"), "rank_ic": x.get("rank_ic"),
             "oos_rank_ic": x.get("oos_rank_ic"), "weight": x.get("weight"),
             "quality": x.get("quality"), "stability": x.get("stability")}
            for x in enabled[:20]
        ],
    })


@app.get("/api/factors")
async def api_factors_list():
    try:
        from factors.registry import FactorRegistry
        reg = FactorRegistry()
        return JSONResponse({"ok": True, "enabled": reg.list_enabled(), "all": reg.list_all(), "summary": reg.summary()})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


def _train_worker(limit: int) -> None:
    try:
        from models.ensemble import EnsembleTrainer
        logger.info("train start limit=%s", limit)
        # 训练优先 5m 本地长历史
        df, source = _load_history_df(limit, prefer_bar="5m")
        result = EnsembleTrainer().train(df)
        if isinstance(result, dict):
            result["source"] = source
            result["bars"] = len(df)
        try:
            _service.reload_models()
        except Exception:
            pass
        with _train_lock:
            _train_state.update({
                "running": False,
                "last_error": None if result.get("ok") else result.get("error"),
                "finished_at": time.time(),
                "last_result": result,
            })
        logger.info("train done ok=%s source=%s", result.get("ok"), source)
    except Exception as e:
        logger.exception("train failed")
        with _train_lock:
            _train_state.update({"running": False, "last_error": str(e), "finished_at": time.time()})


@app.post("/api/model/train")
async def api_train(limit: int = Query(5000, ge=200, le=100000)):
    with _train_lock:
        if _train_state.get("running"):
            return JSONResponse({"ok": False, "error": "训练进行中"}, status_code=409)
        _train_state.update({"running": True, "last_error": None, "started_at": time.time(), "finished_at": None})
    threading.Thread(target=_train_worker, args=(limit,), name="ensemble-train", daemon=True).start()
    return JSONResponse({"ok": True, "message": "Ensemble 训练已启动（优先 okx_history 5m）"})


@app.get("/api/model/status")
async def api_model_status():
    with _train_lock:
        train = dict(_train_state)
    try:
        from models.ensemble import EnsembleModel
        m = EnsembleModel.load()
        meta = m.meta if m.is_ready() else {}
        ready = m.is_ready()
    except Exception as e:
        meta, ready = {"error": str(e)}, False
    return JSONResponse({"ok": True, "ready": ready, "meta": meta, "train": train})


@app.get("/api/history/status")
async def api_history_status():
    try:
        from data.history_store import db_status, load_ohlcv
        st = db_status()
        sample = None
        if st.get("found"):
            df = load_ohlcv(symbol="BTC-USDT-SWAP", bar="5m", limit=3)
            if df is not None and not df.empty:
                sample = {
                    "n_preview": len(df),
                    "first": str(df["ts"].iloc[0]),
                    "last": str(df["ts"].iloc[-1]),
                    "last_close": float(df["close"].iloc[-1]),
                }
        return JSONResponse({"ok": True, **st, "sample_5m": sample})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/api/cache/stats")
async def api_cache_stats():
    return {
        "ok": True,
        "candles": get_candles_cache().stats(),
        "predict_disk": _disk_pred.stats(),
        "memory_periods": list(_predict_cache.keys()),
        "calibration": {
            "temperature": _service.calibrator.temperature,
            "bias": _service.calibrator.bias,
        },
    }


@app.get("/health")
async def health():
    try:
        from data.history_store import db_status
        hist = db_status()
    except Exception:
        hist = {"found": False}
    return {
        "status": "ok",
        "cache_periods": list(_predict_cache.keys()),
        "bg_alive": bool(_bg_thread and _bg_thread.is_alive()),
        "ensemble_ready": bool(getattr(_service, "ensemble", None) and _service.ensemble.is_ready()),
        "history_db": hist,
    }
