"""
双引擎实时界面（中文）
因子引擎 + 统计引擎；TradingView Lightweight Charts 展示 5m K 线
（历史官方 5m + 1m 合成实时 5m）。

启动：
    uvicorn btc_predict.web.app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
from pathlib import Path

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

app = FastAPI(title="BTC 双引擎实时概率", version="0.4.0")

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

_service = DualEngineService()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/predict")
async def api_predict(
    period: str = Query("15m", description="展示周期: 5m / 15m / 1h"),
):
    try:
        data = _service.run(period=period, include_taker=False)
        return JSONResponse(data)
    except Exception as e:
        logger.exception("predict failed")
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/health")
async def health():
    return {"status": "ok"}
