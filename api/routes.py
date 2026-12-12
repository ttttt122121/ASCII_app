"""HTTP-маршруты загрузки файлов и задач конвертации. Ни загрузка, ни создание задачи конвертацию не запускают."""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from starlette.requests import ClientDisconnect

from engine.config import STANDARD

from . import uploads
from .jobs import JOB_STATUSES, Job
from .uploads import UploadError

logger = logging.getLogger("ascii_api")
router = APIRouter()


class UploadResponse(BaseModel):
    upload_id: str
    status: Literal["ready", "requires_confirmation"]
    file_type: Literal["image", "animation", "video"]
    format: Literal["jpeg", "png", "webp", "gif", "mp4"]     # по содержимому файла, а не по имени
    original_filename: str                                   # только для показа; на диске имя генерируется
    size_bytes: int
    width: int
    height: int
    duration_seconds: float | None            # анимация и видео
    frame_count: int | None                   # GIF и видео
    has_audio: bool | None                    # только видео
    requires_confirmation: bool               # True: GIF длиннее лимита, нужно подтвердить обработку первых секунд
    max_processing_seconds: float | None      # для анимации: сколько секунд будет обработано


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict = {}


class ErrorResponse(BaseModel):
    error: ErrorBody


_MULTIPART_FILE = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object", "required": ["file"], "properties": {"file": {"type": "string", "format": "binary"}}}}}}}


def _error(status: int, code: str, message: str, details: dict | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, "details": details or {}}})


@router.post(
    "/uploads", response_model=UploadResponse, openapi_extra=_MULTIPART_FILE,
    responses={400: {"model": ErrorResponse, "description": "Повреждённый файл, неподдерживаемый формат или некорректный запрос"},
               413: {"model": ErrorResponse, "description": "Превышен лимит размера"},
               422: {"model": ErrorResponse, "description": "Файл не соответствует ограничениям (длительность, размер кадра) или нет поля file"},
               500: {"model": ErrorResponse, "description": "Внутренняя ошибка сохранения или проверки"}},
)
async def create_upload(request: Request):
    """Принимает файл (multipart/form-data, поле `file`), проверяет его содержимое и сохраняет в хранилище загрузок.

    Конвертация не запускается. Для GIF длиннее 5 секунд возвращается `requires_confirmation`: файл при этом сохранён.
    """
    upload_root = request.app.state.settings.upload_root
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > uploads.LIMITS.max_body_bytes:        # слишком большое тело не читаем вовсе
        return _error(413, "file_too_large", "Запрос слишком большой.", {"max_bytes": uploads.LIMITS.max_body_bytes})

    upload_id = uuid.uuid4().hex
    tmp = None
    try:
        received = await uploads.receive_file(request.stream(), request.headers.get("content-type", ""), upload_root)
        tmp = received.path
        info = await asyncio.to_thread(uploads.inspect_file, tmp, received.detected)
        await asyncio.to_thread(uploads.commit, tmp, upload_root, upload_id, info.extension)
        tmp = None
    except UploadError as err:
        logger.info("Загрузка отклонена: %s", err.code)
        return _error(err.status, err.code, str(err), err.details)
    except ClientDisconnect:
        logger.info("Клиент оборвал загрузку")
        return _error(400, "invalid_request", "Загрузка прервана клиентом.")
    except OSError:
        logger.exception("Ошибка сохранения загрузки")
        return _error(500, "storage_error", "Не удалось сохранить файл. Попробуйте позже.")
    except Exception:
        logger.exception("Непредвиденная ошибка загрузки")
        return _error(500, "internal_error", "Внутренняя ошибка сервера.")
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)

    animation = info.file_type == "animation"
    return UploadResponse(
        upload_id=upload_id, status="requires_confirmation" if info.requires_confirmation else "ready",
        file_type=info.file_type, format=info.format, original_filename=received.original_filename,
        size_bytes=received.size, width=info.width, height=info.height, duration_seconds=info.duration_seconds,
        frame_count=info.frame_count, has_audio=info.has_audio, requires_confirmation=info.requires_confirmation,
        max_processing_seconds=uploads.LIMITS.animation_seconds if animation else None)


# ----------------------------------------------------------------------------- задачи


class JobCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    upload_id: str = Field(pattern=uploads.UPLOAD_ID_RE.pattern)
    mode: Literal["standard", "detailed"] = "standard"
    keep_audio: StrictBool = True              # учитывается только для MP4
    confirm_truncate: StrictBool = False       # учитывается только для GIF длиннее лимита


class JobResponse(BaseModel):
    job_id: str
    upload_id: str
    status: Literal[JOB_STATUSES]              # type: ignore[valid-type]
    file_type: Literal["image", "animation", "video"]
    format: Literal["jpeg", "png", "webp", "gif", "mp4"]
    mode: Literal["standard", "detailed"]      # фактически применяемый режим
    keep_audio: bool | None                    # None: файл не MP4
    confirm_truncate: bool                     # True: обрезка GIF подтверждена и действительно нужна
    created_at: str
    updated_at: str
    result_path: str | None
    error_code: str | None


def _job_response(job: Job) -> JobResponse:
    return JobResponse(**vars(job))


@router.post(
    "/jobs", response_model=JobResponse, status_code=201,
    responses={404: {"model": ErrorResponse, "description": "Загрузка с таким upload_id не найдена"},
               422: {"model": ErrorResponse, "description": "Некорректные параметры, файл не прошёл проверку "
                                                            "или GIF длиннее лимита без confirm_truncate"},
               500: {"model": ErrorResponse, "description": "Внутренняя ошибка"}},
)
async def create_job(body: JobCreateRequest, request: Request):
    """Создаёт задачу конвертации для ранее загруженного файла со статусом `queued`.

    Конвертация не запускается. Файл повторно проверяется теми же правилами, что и при загрузке.
    Анимированный GIF всегда обрабатывается в режиме `standard` (как в движке), `keep_audio` хранится только для MP4.
    """
    state = request.app.state
    found = await asyncio.to_thread(uploads.find_upload, state.settings.upload_root, body.upload_id)
    if found is None:
        return _error(404, "upload_not_found", "Загрузка не найдена.", {"upload_id": body.upload_id})
    path, expected = found
    try:
        info = await asyncio.to_thread(uploads.inspect_file, path, expected)
    except UploadError as err:
        logger.info("Загруженный файл не прошёл проверку при создании задачи: %s", err.code)
        return _error(err.status if err.status >= 500 else 422, err.code, str(err), err.details)
    except OSError:
        logger.exception("Ошибка чтения загрузки")
        return _error(500, "storage_error", "Не удалось прочитать загруженный файл. Попробуйте позже.")

    if info.requires_confirmation and not body.confirm_truncate:
        limit = uploads.LIMITS.animation_seconds
        return _error(422, "truncation_required",
                      f"GIF длится {info.duration_seconds:.1f} с, максимум {limit:g} с. "
                      "Для обработки первой части передайте confirm_truncate=true.",
                      {"source_seconds": info.duration_seconds, "limit_seconds": limit})

    try:
        job = await asyncio.to_thread(
            state.job_store.create, upload_id=body.upload_id, file_type=info.file_type, format=info.format,
            mode=STANDARD if info.file_type == "animation" else body.mode,
            keep_audio=body.keep_audio if info.file_type == "video" else None,
            confirm_truncate=info.requires_confirmation)
    except Exception:
        logger.exception("Не удалось сохранить задачу")
        return _error(500, "storage_error", "Не удалось сохранить задачу. Попробуйте позже.")
    logger.info("Создана задача %s (%s, %s)", job.job_id, job.file_type, job.mode)
    return _job_response(job)


@router.get(
    "/jobs/{job_id}", response_model=JobResponse,
    responses={404: {"model": ErrorResponse, "description": "Задача не найдена"},
               500: {"model": ErrorResponse, "description": "Внутренняя ошибка"}},
)
async def get_job(job_id: str, request: Request):
    """Возвращает сохранённую информацию о задаче."""
    try:
        job = await asyncio.to_thread(request.app.state.job_store.get, job_id)
    except Exception:
        logger.exception("Не удалось прочитать задачу")
        return _error(500, "storage_error", "Не удалось прочитать задачу. Попробуйте позже.")
    if job is None:
        return _error(404, "job_not_found", "Задача не найдена.", {"job_id": job_id})
    return _job_response(job)
