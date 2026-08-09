"""
双引擎实时界面（中文）

线程/异步优化：
- 阻塞的 OKX + 预测放到线程池（asyncio.to_thread），不堵事件循环
- 后台刷新线程维护最新预测缓存，请求优先读缓存
- 因子挖掘在独立后台线程执行，通过 /api/factors/mine 触发与查状态

启动：
    uvicorn btc_predict.web.app:app --host 0.0.0.0 --port 8000
"""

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

from btc_predict.predict.dual_engine import DualEngineService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("btc_predict.web")

app = FastAPI(title="BTC 双引擎实时概率", version="0.5.0")

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

_service = DualEngineService()

# ---------- 预测结果缓存（后台线程刷新） ----------
_cache_lock = threading.Lock()
_predict_cache: Dict[str, Any] = {}  # period -> payload
_predict_cache_ts: Dict[str, float] = {}
_CACHE_TTL = 8.0  # 秒内直接返回缓存
_bg_stop = threading.Event()
_bg_thread: Optional[threading.Thread] = None

# ---------- 挖掘任务状态 ----------
_mine_lock = threading.Lock()
_mine_state: Dict[str, Any] = {
    "running": False,
    "last_error": None,
    "last_result": None,
    "started_at": None,
    "finished_at": None,
}


def _run_predict_sync(period: str) -> Dict[str, Any]:
    return _service.run(period=period, include_taker=False)


def _bg_refresh_loop() -> None:
    """后台每隔几秒刷新默认周期，减少请求时阻塞。"""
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
        except Exception as e:
            logger.warning("bg refresh %s failed: %s", period, e)
        _bg_stop.wait(4.0)


@app.on_event("startup")
def on_startup() -> None:
    global _bg_thread
    _bg_stop.clear()
    _bg_thread = threading.Thread(target=_bg_refresh_loop, name="predict-bg", daemon=True)
    _bg_thread.start()
    logger.info("background predict refresher started")


@app.on_event("shutdown")
def on_shutdown() -> None:
    _bg_stop.set()
    if _bg_thread and _bg_thread.is_alive():
        _bg_thread.join(timeout=2.0)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/predict")
async def api_predict(
    period: str = Query("15m", description="展示周期: 5m / 15m / 1h"),
    force: int = Query(0, description="1=忽略缓存强制刷新"),
):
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

    try:
        # 阻塞 IO 放到线程池，不堵事件循环
        data = await asyncio.to_thread(_run_predict_sync, period)
        with _cache_lock:
            _predict_cache[period] = data
            _predict_cache_ts[period] = time.monotonic()
        data = dict(data)
        data["cached"] = False
        return JSONResponse(data)
    except Exception as e:
        logger.exception("predict failed")
        # 失败时尝试返回旧缓存
        with _cache_lock:
            if period in _predict_cache:
                data = dict(_predict_cache[period])
                data["cached"] = True
                data["stale"] = True
                data["error"] = str(e)
                return JSONResponse(data)
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


def _mine_worker(limit: int, min_ic: float, min_oos: float) -> None:
    global _mine_state
    try:
        from btc_predict.factors.miner import FactorMiner

        miner = FactorMiner(
            min_abs_rank_ic=min_ic,
            min_oos_rank_ic=min_oos,
            max_factors=18,
            candle_limit=limit,
        )
        results = miner.mine()
        enabled = [r for r in results if r.get("enabled")]
        # 热加载因子引擎
        try:
            _service.factor.reload_registry()
        except Exception:
            pass
        with _mine_lock:
            _mine_state.update(
                {
                    "running": False,
                    "last_error": None,
                    "finished_at": time.time(),
                    "last_result": {
                        "written": len(results),
                        "enabled": len(enabled),
                        "top": [
                            {
                                "name": r["name"],
                                "rank_ic": r.get("rank_ic"),
                                "oos_rank_ic": r.get("oos_rank_ic"),
                            }
                            for r in enabled[:8]
                        ],
                    },
                }
            )
    except Exception as e:
        logger.exception("mine worker failed")
        with _mine_lock:
            _mine_state.update(
                {
                    "running": False,
                    "last_error": str(e),
                    "finished_at": time.time(),
                }
            )


@app.post("/api/factors/mine")
async def api_mine(
    limit: int = Query(400, ge=100, le=900),
    min_ic: float = Query(0.025, ge=0.005, le=0.2),
    min_oos: float = Query(0.015, ge=0.0, le=0.2),
):
    with _mine_lock:
        if _mine_state.get("running"):
            return JSONResponse({"ok": False, "error": "挖掘任务正在进行中"}, status_code=409)
        _mine_state.update(
            {
                "running": True,
                "last_error": None,
                "started_at": time.time(),
                "finished_at": None,
            }
        )
    t = threading.Thread(
        target=_mine_worker,
        args=(limit, min_ic, min_oos),
        name="factor-miner",
        daemon=True,
    )
    t.start()
    return JSONResponse({"ok": True, "message": "挖掘已在后台启动"})


@app.get("/api/factors/status")
async def api_factors_status():
    with _mine_lock:
        state = dict(_mine_state)
    try:
        from btc_predict.factors.registry import FactorRegistry

        summary = FactorRegistry().summary()
    except Exception as e:
        summary = {"error": str(e)}
    return JSONResponse({"ok": True, "mine": state, "registry": summary})


@app.get("/api/factors")
async def api_factors_list():
    try:
        from btc_predict.factors.registry import FactorRegistry

        reg = FactorRegistry()
        return JSONResponse(
            {
                "ok": True,
                "enabled": reg.list_enabled(),
                "all": reg.list_all(),
                "summary": reg.summary(),
            }
        )
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/health")
async def health():
    with _cache_lock:
        cache_periods = list(_predict_cache.keys())
    return {
        "status": "ok",
        "cache_periods": cache_periods,
        "bg_alive": bool(_bg_thread and _bg_thread.is_alive()),
    }
