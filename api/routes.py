"""HTTP-маршруты загрузки файлов. Конвертацию загрузка не запускает."""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.requests import ClientDisconnect

from . import uploads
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
