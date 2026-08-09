"""1D 预测路由；在 app 启动时 register_1d_routes(app, daily_service)。"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import Query
from fastapi.responses import JSONResponse

logger = logging.getLogger("web.api_1d")


def register_1d_routes(app: Any, daily_service: Any) -> None:
    @app.get("/api/predict/1d")
    async def api_predict_1d(force: int = Query(0)):
        try:
            data = await asyncio.to_thread(daily_service.run, bool(force))
            return JSONResponse(data)
        except Exception as e:
            logger.exception("predict 1d failed")
            return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
