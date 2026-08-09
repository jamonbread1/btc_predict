"""实时界面 + 数据管理 + 权重训练 + 回测 + 1D。"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Body, FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from util.logging_setup import setup_logging
from util.cache import get_candles_cache, get_predict_disk_cache
from predict.dual_engine import DualEngineService
from predict.daily_engine import DailyEngineService
from web.api_1d import register_1d_routes

setup_logging()
logger = logging.getLogger("web")

app = FastAPI(title="BTC 预测工作台", version="1.4.0")
TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
_service = DualEngineService()
_daily = DailyEngineService()
register_1d_routes(app, _daily)

_cache_lock = threading.Lock()
_predict_cache: Dict[str, Any] = {}
_predict_cache_ts: Dict[str, float] = {}
_CACHE_TTL = 8.0
_bg_stop = threading.Event()
_bg_thread: Optional[threading.Thread] = None

_mine_lock = threading.Lock()
_mine_state: Dict[str, Any] = {"running": False, "last_error": None, "last_result": None, "started_at": None, "finished_at": None}
_train_lock = threading.Lock()
_train_state: Dict[str, Any] = {"running": False, "last_error": None, "last_result": None, "started_at": None, "finished_at": None}
_validate_lock = threading.Lock()
_validate_state: Dict[str, Any] = {"running": False, "last_error": None, "last_result": None, "started_at": None, "finished_at": None}
_sync_lock = threading.Lock()
_sync_state: Dict[str, Any] = {"running": False, "last_error": None, "last_result": None}
_wtrain_lock = threading.Lock()
_wtrain_state: Dict[str, Any] = {"running": False, "last_error": None, "last_result": None}
_bt_lock = threading.Lock()
_bt_state: Dict[str, Any] = {"running": False, "last_error": None, "last_result": None, "started_at": None, "finished_at": None}

_disk_pred = get_predict_disk_cache()


def _load_history_df(limit: int, prefer_bar: str = "5m"):
    from data.history_store import load_ohlcv, db_status
    st = db_status()
    df, source = None, "none"
    if st.get("found"):
        for bar in (prefer_bar, "5m", "1m"):
            df = load_ohlcv(symbol="BTC-USDT-SWAP", bar=bar, limit=limit)
            if df is not None and len(df) >= 200:
                source = f"okx_history:{bar}"
                break
            df = None
    if df is None or len(df) < 200:
        from factors.miner import FactorMiner
        df = FactorMiner(candle_limit=min(limit, 8000)).fetch_history()
        source = "okx_api_5m"
    if "vol" not in df.columns and "volume" in df.columns:
        df = df.copy(); df["vol"] = df["volume"]
    if "volume" not in df.columns and "vol" in df.columns:
        df = df.copy(); df["volume"] = df["vol"]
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
        _bg_stop.wait(5.0)


@app.on_event("startup")
def on_startup() -> None:
    global _bg_thread
    _bg_stop.clear()
    _bg_thread = threading.Thread(target=_bg_refresh_loop, name="predict-bg", daemon=True)
    _bg_thread.start()
    try:
        from data.pred_log import _connect
        _connect().close()
    except Exception as e:
        logger.debug("pred_log init: %s", e)
    logger.info("startup ok (5m aligned + 1d routes)")


@app.on_event("shutdown")
def on_shutdown() -> None:
    _bg_stop.set()


def _render_index(request: Request):
    try:
        return templates.TemplateResponse(request, "index.html")
    except TypeError:
        return templates.TemplateResponse("index.html", {"request": request})


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return _render_index(request)


@app.get("/api/predict")
async def api_predict(period: str = Query("5m"), force: int = Query(0)):
    period = period if period in ("5m", "15m", "1h") else "5m"
    now = time.monotonic()
    if not force:
        with _cache_lock:
            ts = _predict_cache_ts.get(period, 0)
            if period in _predict_cache and (now - ts) < _CACHE_TTL:
                data = dict(_predict_cache[period]); data["cached"] = True; data["cache_age_sec"] = round(now - ts, 2)
                return JSONResponse(data)
    try:
        data = await asyncio.to_thread(_run_predict_sync, period)
        with _cache_lock:
            _predict_cache[period] = data
            _predict_cache_ts[period] = time.monotonic()
        out = dict(data); out["cached"] = False
        return JSONResponse(out)
    except Exception as e:
        logger.exception("predict failed")
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


def _mine_worker(limit: int, min_ic: float, min_oos: float) -> None:
    try:
        from factors.miner import FactorMiner
        df, source = _load_history_df(limit, prefer_bar="5m")
        miner = FactorMiner(
            min_abs_rank_ic=min_ic,
            min_oos_rank_ic=min_oos,
            max_factors=14,
            candle_limit=limit,
            mine_ratio=0.75,
            use_polymarket=True,
        )
        results = miner.mine(df=df)
        enabled = [r for r in results if r.get("enabled")]
        try:
            _service.reload_models()
        except Exception:
            pass
        with _mine_lock:
            _mine_state.update({
                "running": False,
                "last_error": None,
                "finished_at": time.time(),
                "last_result": {
                    "written": len(results),
                    "enabled": len(enabled),
                    "source": source,
                    "bars": len(df),
                    "mine_ratio": 0.75,
                    "bar": "5m",
                },
            })
    except Exception as e:
        logger.exception("mine failed")
        with _mine_lock:
            _mine_state.update({"running": False, "last_error": str(e), "finished_at": time.time()})


@app.post("/api/factors/mine")
async def api_mine(
    limit: int = Query(8000, ge=500, le=50000),
    min_ic: float = Query(0.025),
    min_oos: float = Query(0.015),
):
    with _mine_lock:
        if _mine_state.get("running"):
            return JSONResponse({"ok": False, "error": "挖掘中"}, status_code=409)
        _mine_state.update({"running": True, "last_error": None, "started_at": time.time()})
    threading.Thread(target=_mine_worker, args=(limit, min_ic, min_oos), daemon=True).start()
    return JSONResponse({"ok": True, "bar": "5m", "limit": limit})


def _validate_worker(limit: int) -> None:
    try:
        from factors.validate import validate_registry
        df, source = _load_history_df(limit, prefer_bar="5m")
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
                "finished_at": time.time(),
                "last_result": result,
            })
    except Exception as e:
        with _validate_lock:
            _validate_state.update({"running": False, "last_error": str(e), "finished_at": time.time()})


@app.post("/api/factors/validate")
async def api_validate(limit: int = Query(5000, ge=500, le=50000)):
    with _validate_lock:
        if _validate_state.get("running"):
            return JSONResponse({"ok": False, "error": "验证中"}, status_code=409)
        _validate_state.update({"running": True, "started_at": time.time()})
    threading.Thread(target=_validate_worker, args=(limit,), daemon=True).start()
    return JSONResponse({"ok": True})


@app.get("/api/factors/status")
async def api_factors_status():
    with _mine_lock:
        mine = dict(_mine_state)
    with _validate_lock:
        validate = dict(_validate_state)
    try:
        from factors.registry import FactorRegistry
        reg = FactorRegistry()
        summary, enabled = reg.summary(), reg.list_enabled()
    except Exception as e:
        summary, enabled = {"error": str(e)}, []
    return JSONResponse({
        "ok": True,
        "mine": mine,
        "validate": validate,
        "registry": summary,
        "enabled_factors": [
            {
                "name": x.get("name"),
                "rank_ic": x.get("rank_ic"),
                "oos_rank_ic": x.get("oos_rank_ic"),
                "weight": x.get("weight"),
            }
            for x in enabled[:20]
        ],
    })


def _train_worker(limit: int, tune: bool = True) -> None:
    try:
        from models.ensemble import EnsembleTrainer
        df, source = _load_history_df(limit, prefer_bar="5m")
        result = EnsembleTrainer(
            tune=tune,
            n_trials_lgbm=12,
            n_trials_rf=8,
            test_ratio=0.2,
        ).train(df)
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
    except Exception as e:
        logger.exception("train failed")
        with _train_lock:
            _train_state.update({"running": False, "last_error": str(e), "finished_at": time.time()})


@app.post("/api/model/train")
async def api_train(
    limit: int = Query(5000, ge=200, le=100000),
    tune: int = Query(1, ge=0, le=1),
):
    with _train_lock:
        if _train_state.get("running"):
            return JSONResponse({"ok": False, "error": "训练中"}, status_code=409)
        _train_state.update({"running": True, "started_at": time.time()})
    threading.Thread(target=_train_worker, args=(limit, bool(tune)), daemon=True).start()
    return JSONResponse({"ok": True, "tune": bool(tune)})


@app.get("/api/model/status")
async def api_model_status():
    with _train_lock:
        train = dict(_train_state)
    try:
        from models.ensemble import EnsembleModel
        m = EnsembleModel.load()
        ready, meta = m.is_ready(), (m.meta if m.is_ready() else {})
    except Exception as e:
        ready, meta = False, {"error": str(e)}
    return JSONResponse({"ok": True, "ready": ready, "meta": meta, "train": train})


def _sync5m_worker(pages: int) -> None:
    try:
        from data.sync_5m import sync_5m_candles
        result = sync_5m_candles(pages=pages)
        try:
            _service.invalidate_5m_cache()
        except Exception:
            pass
        with _sync_lock:
            _sync_state.update({
                "running": False,
                "last_error": None if result.get("ok") else result.get("error"),
                "last_result": result,
                "finished_at": time.time(),
            })
    except Exception as e:
        with _sync_lock:
            _sync_state.update({"running": False, "last_error": str(e), "finished_at": time.time()})


@app.post("/api/data/sync5m")
async def api_sync5m(pages: int = Query(8, ge=1, le=50)):
    with _sync_lock:
        if _sync_state.get("running"):
            return JSONResponse({"ok": False, "error": "同步进行中"}, status_code=409)
        _sync_state.update({"running": True, "last_error": None, "started_at": time.time()})
    threading.Thread(target=_sync5m_worker, args=(pages,), daemon=True).start()
    return JSONResponse({"ok": True, "message": "5m K 线同步已启动"})


@app.get("/api/data/status")
async def api_data_status():
    with _sync_lock:
        sync = dict(_sync_state)
    try:
        from data.history_store import db_status, load_ohlcv
        st = db_status()
        sample = None
        if st.get("found"):
            df = load_ohlcv(symbol="BTC-USDT-SWAP", bar="5m", limit=5)
            if df is not None and not df.empty:
                sample = {
                    "first": str(df["ts"].iloc[0]),
                    "last": str(df["ts"].iloc[-1]),
                    "last_close": float(df["close"].iloc[-1]),
                    "n": len(df),
                }
        return JSONResponse({"ok": True, "sync": sync, **st, "sample_5m": sample})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/api/history/status")
async def api_history_status():
    return await api_data_status()


@app.get("/api/macro")
async def api_macro():
    try:
        from data.macro_signals import collect_macro_bundle
        from data.history_store import load_ohlcv
        df = load_ohlcv(symbol="BTC-USDT-SWAP", bar="5m", limit=80)
        if df is None or df.empty:
            snap = _service.fetcher.fetch(candle_limit=120, include_taker=False)
            df = snap.candles_1m
        bundle = collect_macro_bundle(df)
        return JSONResponse({"ok": True, "macro": bundle})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/api/weights")
async def api_weights_get():
    from models.weights import WeightStore
    return JSONResponse({"ok": True, **WeightStore().get()})


@app.post("/api/weights")
async def api_weights_set(payload: Dict[str, Any] = Body(...)):
    from models.weights import WeightStore
    ws = WeightStore()
    data = ws.set_manual(engine=payload.get("engine"), macro=payload.get("macro"))
    try:
        _service.reload_models()
    except Exception:
        pass
    return JSONResponse({"ok": True, **data})


def _weight_train_worker(limit: int) -> None:
    try:
        from models.weights import WeightStore

        df, source = _load_history_df(min(limit, 4000), prefer_bar="5m")
        if len(df) < 200:
            df, source = _load_history_df(limit, prefer_bar="5m")

        ws = WeightStore()
        scored = ws.score_engines_on_history(df, step=8, min_hist=100, max_points=150)
        if not scored.get("ok"):
            result = scored
        else:
            result = ws.train_from_engine_scores(scored, trials=200)
            result["source"] = source
            result["bars"] = len(df)
            result["score_points"] = scored.get("n")
            result["step"] = scored.get("step")

        try:
            _service.reload_models()
        except Exception:
            pass
        with _wtrain_lock:
            _wtrain_state.update({
                "running": False,
                "last_error": None if result.get("ok") else result.get("error"),
                "last_result": result,
                "finished_at": time.time(),
            })
    except Exception as e:
        logger.exception("weight train failed")
        with _wtrain_lock:
            _wtrain_state.update({"running": False, "last_error": str(e), "finished_at": time.time()})


@app.post("/api/weights/train")
async def api_weights_train(limit: int = Query(3000, ge=200, le=50000)):
    with _wtrain_lock:
        if _wtrain_state.get("running"):
            return JSONResponse({"ok": False, "error": "权重训练中"}, status_code=409)
        _wtrain_state.update({"running": True, "started_at": time.time(), "last_error": None})
    threading.Thread(target=_weight_train_worker, args=(limit,), daemon=True).start()
    return JSONResponse({"ok": True, "message": "真实引擎权重训练已启动（可能需数分钟）"})


@app.get("/api/weights/status")
async def api_weights_status():
    with _wtrain_lock:
        wt = dict(_wtrain_state)
    from models.weights import WeightStore
    return JSONResponse({"ok": True, "train": wt, **WeightStore().get()})


def _backtest_worker(n_bars: int, train_ratio: float, step: int) -> None:
    try:
        from predict.backtest import run_direction_backtest

        df, source = _load_history_df(max(n_bars, 500), prefer_bar="5m")
        result = run_direction_backtest(
            df,
            n_bars=n_bars,
            train_ratio=train_ratio,
            step=step,
            record_log=True,
            use_calibration=True,
            use_bias=False,
        )
        if isinstance(result, dict):
            result["source"] = source
        with _bt_lock:
            _bt_state.update({
                "running": False,
                "last_error": None if result.get("ok") else result.get("error"),
                "last_result": result,
                "finished_at": time.time(),
            })
    except Exception as e:
        logger.exception("backtest failed")
        with _bt_lock:
            _bt_state.update({"running": False, "last_error": str(e), "finished_at": time.time()})


@app.post("/api/backtest/run")
async def api_backtest_run(
    n_bars: int = Query(2000, ge=300, le=20000),
    train_ratio: float = Query(0.7, ge=0.5, le=0.85),
    step: int = Query(1, ge=1, le=20),
):
    """从最新往前 n_bars 根 5m；标签 close[t+1]>close[t]；冻结当前模型。"""
    with _bt_lock:
        if _bt_state.get("running"):
            return JSONResponse({"ok": False, "error": "回测进行中"}, status_code=409)
        _bt_state.update({"running": True, "last_error": None, "started_at": time.time()})
    threading.Thread(
        target=_backtest_worker, args=(n_bars, train_ratio, step), daemon=True
    ).start()
    return JSONResponse({
        "ok": True,
        "message": "回测已启动",
        "n_bars": n_bars,
        "train_ratio": train_ratio,
        "step": step,
        "label": "close[t+1] > close[t]",
    })


@app.get("/api/backtest/status")
async def api_backtest_status():
    with _bt_lock:
        st = dict(_bt_state)
    return JSONResponse({"ok": True, **st})


@app.get("/api/pred_log/status")
async def api_pred_log_status():
    try:
        from data.pred_log import summary
        return JSONResponse(summary(limit=25))
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/health")
async def health():
    return {"status": "ok", "bg_alive": bool(_bg_thread and _bg_thread.is_alive()), "version": "1.4.0"}
