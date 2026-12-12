"""FastAPI-приложение. Запуск: uvicorn api.main:app"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from engine.service import ConversionService

from .config import Settings
from .routes import router

logger = logging.getLogger("ascii_api")


def get_conversion_service(request: Request) -> ConversionService:
    """Зависимость FastAPI для будущих endpoint'ов: Depends(get_conversion_service)."""
    return request.app.state.conversion_service


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=settings.logging_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        # Создание сервиса ничего не обрабатывает и не требует FFmpeg/шрифта: они проверяются при конвертации.
        app.state.settings = settings
        app.state.conversion_service = ConversionService(settings.output_root, log=logger.debug)
        logger.info("API запущен, корень задач: %s, корень загрузок: %s", settings.output_root, settings.upload_root)
        yield

    app = FastAPI(title="ASCII_app API", version="0.1.0", lifespan=lifespan)
    app.include_router(router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
