"""FastAPI 应用入口：静态单页 + REST API。

启动：
    uvicorn src.web.app:app --host 0.0.0.0 --port 8501
或：
    python app.py / python cli.py ui
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.core.jobs import JobManager
from src.core.market_loop import MarketLoop
from src.core.settings import get_settings
from src.web.api import router as api_router

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动后台行情循环（若用户在设置中开着）
    if get_settings().get("auto_market_loop", True):
        MarketLoop.instance().start()
    yield
    MarketLoop.instance().stop()


def create_app() -> FastAPI:
    app = FastAPI(title="BTC 5m 量化终端", lifespan=lifespan)
    app.include_router(api_router)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()


def main(host: str = "0.0.0.0", port: int = 8501) -> None:
    import uvicorn

    uvicorn.run(
        "src.web.app:app",
        host=host,
        port=port,
        log_level="info",
        workers=1,  # 单进程：市场循环/任务管理器为进程内单例
    )


if __name__ == "__main__":
    main()
