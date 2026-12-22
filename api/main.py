"""FastAPI-приложение. Запуск: uvicorn api.main:app"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from engine.service import ConversionService

from .config import Settings
from .convert_process import ProcessConverter
from .jobs import JobStore
from .limits import InspectionRunner, Limits
from .routes import router
from .storage import StorageManager
from .worker import Worker

logger = logging.getLogger("ascii_api")


def create_app(settings: Settings | None = None, *, run_worker: bool = True) -> FastAPI:
    """run_worker=False создаёт приложение без фонового Worker (задачи остаются в queued); нужен только тестам."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=settings.logging_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        # Создание сервиса ничего не обрабатывает и не требует FFmpeg/шрифта: они проверяются при конвертации.
        app.state.settings = settings
        app.state.limits = Limits(settings.max_concurrent_uploads, settings.max_concurrent_downloads)
        app.state.inspections = InspectionRunner(settings.max_concurrent_uploads)
        app.state.conversion_service = ConversionService(settings.output_root, log=logger.debug)
        app.state.job_store = JobStore(settings.database_path)
        app.state.job_store.init()
        converter = ProcessConverter(settings.output_root, settings.job_timeout_seconds)
        worker = Worker(app.state.job_store, converter, settings.upload_root)
        app.state.worker = worker
        storage = StorageManager(settings, app.state.job_store)
        app.state.storage = storage
        if run_worker:
            worker.start()                  # сначала running от прошлого процесса -> failed, затем поток обработки
            storage.start()                 # очистка после Worker: прерванные задачи уже failed (run_worker=False - без очистки)
        logger.info("API запущен, корень задач: %s, корень загрузок: %s, база: %s",
                    settings.output_root, settings.upload_root, settings.database_path)
        try:
            yield
        finally:
            # Новые задачи не берутся, текущая доводится до конца; join вне event loop, чтобы не блокировать его.
            await asyncio.to_thread(storage.stop)
            await app.state.inspections.stop()          # дожидаемся проверок файлов до остановки Worker
            await asyncio.to_thread(worker.stop)

    app = FastAPI(title="ASCII_app API", version="0.1.0", lifespan=lifespan)
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Ошибки валидации тела запроса - в общем формате ошибок API (как и остальные ответы)."""
        fields = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
                  for e in exc.errors()]
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_request", "message": "Некорректные параметры запроса.", "details": {"errors": fields}}})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
