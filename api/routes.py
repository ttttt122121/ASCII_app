"""HTTP-маршруты загрузки файлов и задач конвертации. Ни загрузка, ни создание задачи конвертацию не запускают."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from starlette.requests import ClientDisconnect

from engine.media import GIF_WARN_TOLERANCE

from . import uploads
from .jobs import JOB_STATUSES, STATUS_COMPLETED, STATUS_FAILED, Job, JobLimitError, QueueFullError
from .limits import Slot
from .storage import InsufficientStorage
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


# Через сколько секунд клиенту стоит повторить запрос (заголовок Retry-After и details.retry_after).
RETRY_AFTER_QUEUE_FULL = 60
RETRY_AFTER_TOO_MANY_JOBS = 30
RETRY_AFTER_BUSY = 5


def _overloaded(code: str, message: str, retry_after: int, limit: int) -> JSONResponse:
    """429 в общем формате ошибок API с заголовком Retry-After."""
    response = _error(429, code, message, {"limit": limit, "retry_after": retry_after})
    response.headers["Retry-After"] = str(retry_after)
    return response


def _queue_full(limit: int) -> JSONResponse:
    return _overloaded("queue_full", "Сервер сейчас занят: очередь обработки заполнена. Попробуйте позже.",
                       RETRY_AFTER_QUEUE_FULL, limit)


def _job_limit(err: JobLimitError) -> JSONResponse:
    if isinstance(err, QueueFullError):
        return _queue_full(err.limit)
    return _overloaded("too_many_jobs", "Для этого файла уже создано максимальное число активных задач. "
                       "Дождитесь их завершения.", RETRY_AFTER_TOO_MANY_JOBS, err.limit)


def _upload_busy(limit: int) -> JSONResponse:
    return _overloaded("upload_busy", "Сервер сейчас принимает максимальное число загрузок. Повторите чуть позже.",
                       RETRY_AFTER_BUSY, limit)


def _download_busy(limit: int) -> JSONResponse:
    return _overloaded("download_busy", "Сервер сейчас отдаёт максимальное число результатов. Повторите чуть позже.",
                       RETRY_AFTER_BUSY, limit)


class _SlotFileResponse(FileResponse):
    """FileResponse, который держит слот скачивания, пока ответ отправляется, и освобождает его при любом
    исходе: успех, обрыв соединения клиентом, отмена запроса, ошибка."""

    def __init__(self, *args, slot: Slot, **kwargs) -> None:
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            slot.release()
            raise
        self._slot = slot

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._slot.release()


def _storage_full() -> JSONResponse:
    return _error(507, "insufficient_storage", "На сервере недостаточно свободного места. Попробуйте позже.")


@router.post(
    "/uploads", response_model=UploadResponse, openapi_extra=_MULTIPART_FILE,
    responses={400: {"model": ErrorResponse, "description": "Повреждённый файл, неподдерживаемый формат или некорректный запрос"},
               413: {"model": ErrorResponse, "description": "Превышен лимит размера"},
               507: {"model": ErrorResponse, "description": "На сервере недостаточно места (insufficient_storage)"},
               429: {"model": ErrorResponse, "description": "Слишком много одновременных загрузок (upload_busy), см. Retry-After"},
               422: {"model": ErrorResponse, "description": "Файл не соответствует ограничениям (длительность, размер кадра) или нет поля file"},
               500: {"model": ErrorResponse, "description": "Внутренняя ошибка сохранения или проверки"}},
)
async def create_upload(request: Request):
    """Принимает файл (multipart/form-data, поле `file`), проверяет его содержимое и сохраняет в хранилище загрузок.

    Конвертация не запускается. Для GIF длиннее 5 секунд возвращается `requires_confirmation`: файл при этом сохранён.
    """
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > uploads.LIMITS.max_body_bytes:        # слишком большое тело не читаем вовсе
        return _error(413, "file_too_large", "Запрос слишком большой.", {"max_bytes": uploads.LIMITS.max_body_bytes})

    limits = request.app.state.limits
    slot = limits.uploads.try_acquire()          # без ожидания: лишняя загрузка отклоняется до чтения тела
    if slot is None:
        logger.warning("Загрузка отклонена: заняты все слоты (%d)", limits.uploads.limit)
        return _upload_busy(limits.uploads.limit)
    try:
        return await _receive_upload(request, declared)
    finally:
        slot.release()                           # и при ошибке, и при отмене запроса


async def _receive_upload(request: Request, declared: str):
    upload_root = request.app.state.settings.upload_root
    try:             # место проверяется до чтения тела: при нехватке файл не принимается вовсе
        await asyncio.to_thread(request.app.state.storage.ensure_upload_space,
                                int(declared) if declared.isdigit() else uploads.LIMITS.max_body_bytes)
    except InsufficientStorage:
        return _storage_full()

    upload_id = uuid.uuid4().hex
    tmp = None
    try:
        received = await uploads.receive_file(request.stream(), request.headers.get("content-type", ""), upload_root)
        tmp = received.path
        info = await request.app.state.inspections.run(uploads.inspect_file, tmp, received.detected)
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
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                # Windows может ещё держать файл; не маскируем исходную ошибку/отмену - уберёт очистка.
                logger.warning("Не удалось удалить временный файл загрузки, повтор при очистке: %s", tmp.name)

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
    confirm_truncate: StrictBool = False       # учитывается только для GIF и MP4-анимации длиннее лимита
    animation: StrictBool = False              # только для MP4: обработать как GIF-анимацию (см. create_job)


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
    error_code: str | None                     # result_path внутренний: файл отдаётся через GET /jobs/{job_id}/result


def _job_response(job: Job) -> JobResponse:
    return JobResponse(**vars(job))            # лишнее поле result_path pydantic отбрасывает (extra="ignore")


@router.post(
    "/jobs", response_model=JobResponse, status_code=201,
    responses={404: {"model": ErrorResponse, "description": "Загрузка с таким upload_id не найдена"},
               422: {"model": ErrorResponse, "description": "Некорректные параметры, файл не прошёл проверку "
                                                            "или GIF длиннее лимита без confirm_truncate"},
               429: {"model": ErrorResponse, "description": "Очередь заполнена (queue_full) или для загрузки уже "
                                                            "создано максимум активных задач (too_many_jobs), см. Retry-After"},
               500: {"model": ErrorResponse, "description": "Внутренняя ошибка"}},
)
async def create_job(body: JobCreateRequest, request: Request):
    """Создаёт задачу конвертации для ранее загруженного файла со статусом `queued`.

    Конвертация не запускается. Файл повторно проверяется теми же правилами, что и при загрузке.
    Выбранный `mode` действует для всех типов файлов, включая анимированный GIF и MP4-анимацию;
    `keep_audio` хранится только для MP4.

    `animation=true` для MP4 (так Telegram передаёт GIF-анимации) включает правила GIF: задача получает
    `file_type=animation` (формат остаётся `mp4`), выбранный режим, без звука, не больше 5 секунд; если видео
    длиннее, нужен `confirm_truncate=true`. Для остальных файлов (в том числе обычного видео без этого флага
    и настоящего GIF) `animation` игнорируется.
    """
    state = request.app.state
    cfg = state.settings
    try:
        await asyncio.to_thread(state.storage.ensure_job_space)
    except InsufficientStorage:
        return _storage_full()
    try:        # быстрый отказ до тяжёлой проверки файла; окончательная атомарная проверка - в JobStore.create
        await asyncio.to_thread(state.job_store.check_limits, body.upload_id, cfg.max_pending_jobs,
                                cfg.max_jobs_per_upload)
    except JobLimitError as err:
        logger.warning("Задача отклонена: %s", err.code)
        return _job_limit(err)
    except Exception:
        logger.exception("Не удалось проверить очередь")
        return _error(500, "storage_error", "Не удалось сохранить задачу. Попробуйте позже.")
    found = await asyncio.to_thread(uploads.find_upload, state.settings.upload_root, body.upload_id)
    if found is None:
        return _error(404, "upload_not_found", "Загрузка не найдена.", {"upload_id": body.upload_id})
    path, expected = found
    try:
        info = await state.inspections.run(uploads.inspect_file, path, expected)
    except UploadError as err:
        logger.info("Загруженный файл не прошёл проверку при создании задачи: %s", err.code)
        return _error(err.status if err.status >= 500 else 422, err.code, str(err), err.details)
    except OSError:
        logger.exception("Ошибка чтения загрузки")
        return _error(500, "storage_error", "Не удалось прочитать загруженный файл. Попробуйте позже.")

    if body.animation and info.file_type == "video":
        # MP4-анимация: правила GIF (5 секунд, без звука, standard); тип в задаче - animation, формат - mp4.
        limit = uploads.LIMITS.animation_seconds
        info = dataclasses.replace(info, file_type="animation", has_audio=None,
                                   requires_confirmation=(info.duration_seconds or 0.0) > limit + GIF_WARN_TOLERANCE)

    if info.requires_confirmation and not body.confirm_truncate:
        limit = uploads.LIMITS.animation_seconds
        return _error(422, "truncation_required",
                      f"Анимация длится {info.duration_seconds:.1f} с, максимум {limit:g} с. "
                      "Для обработки первой части передайте confirm_truncate=true.",
                      {"source_seconds": info.duration_seconds, "limit_seconds": limit})

    def create_if_upload_exists() -> Job | None:
        # Под общей блокировкой с очисткой: загрузку не удалят между проверкой файла и записью задачи.
        with state.storage.lock:
            if uploads.find_upload(state.settings.upload_root, body.upload_id) is None:
                return None
            return state.job_store.create(
                upload_id=body.upload_id, file_type=info.file_type, format=info.format, mode=body.mode,
                keep_audio=body.keep_audio if info.file_type == "video" else None,
                confirm_truncate=info.requires_confirmation,
                max_pending=cfg.max_pending_jobs, max_per_upload=cfg.max_jobs_per_upload)

    try:
        job = await asyncio.to_thread(create_if_upload_exists)
    except JobLimitError as err:
        logger.warning("Задача отклонена: %s", err.code)
        return _job_limit(err)
    except Exception:
        logger.exception("Не удалось сохранить задачу")
        return _error(500, "storage_error", "Не удалось сохранить задачу. Попробуйте позже.")
    if job is None:
        return _error(404, "upload_not_found", "Загрузка не найдена.", {"upload_id": body.upload_id})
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


RESULT_MEDIA_TYPES = {".png": "image/png", ".mp4": "video/mp4"}     # единственные форматы результата движка
_JOB_ID_RE = uploads.UPLOAD_ID_RE                                  # job_id - тоже uuid4().hex


def _resolve_result(output_root: Path, job: Job) -> tuple[Path, str] | None:
    """Путь результата из SQLite не доверенный: файл отдаётся, только если после resolve() (символические
    ссылки раскрыты) он лежит внутри <output_root>/<job_id>/, это обычный файл и расширение из белого списка.
    Возвращает (путь, MIME-тип) или None. Вызывать вне event loop (обращается к файловой системе)."""
    if not job.result_path or not _JOB_ID_RE.fullmatch(job.job_id):
        return None
    try:
        root = output_root.resolve()
        job_dir = (root / job.job_id).resolve()
        path = Path(job.result_path).resolve()
        if job_dir.parent != root or job_dir not in path.parents:
            logger.warning("Задача %s: путь результата вне каталога задачи, выдача отклонена", job.job_id)
            return None
        media_type = RESULT_MEDIA_TYPES.get(path.suffix.lower())
        if media_type is None or not path.is_file():
            return None
    except (OSError, ValueError, RuntimeError):
        return None
    return path, media_type


@router.get(
    "/jobs/{job_id}/result",
    response_class=FileResponse,
    responses={200: {"content": {"image/png": {}, "video/mp4": {}}, "description": "Файл результата (PNG или MP4)"},
               404: {"model": ErrorResponse, "description": "Задача не найдена (job_not_found) "
                                                            "или файл результата отсутствует (result_not_found)"},
               429: {"model": ErrorResponse, "description": "Слишком много одновременных скачиваний (download_busy), см. Retry-After"},
               409: {"model": ErrorResponse, "description": "Задача не завершена (job_not_completed) "
                                                            "или завершилась ошибкой (job_failed)"},
               500: {"model": ErrorResponse, "description": "Внутренняя ошибка"}},
)
async def get_job_result(job_id: str, request: Request):
    """Скачивание результата завершённой задачи: PNG (`image/png`) или MP4 (`video/mp4`) как вложение."""
    state = request.app.state
    slot = state.limits.downloads.try_acquire()      # слот держится, пока файл отправляется клиенту
    if slot is None:
        logger.warning("Скачивание отклонено: заняты все слоты (%d)", state.limits.downloads.limit)
        return _download_busy(state.limits.downloads.limit)
    try:
        response = await _result_response(state, job_id, slot)
    except BaseException:
        slot.release()
        raise
    if not isinstance(response, _SlotFileResponse):
        slot.release()                                # ошибка: файл не отдаётся
    return response


async def _result_response(state, job_id: str, slot: Slot):
    try:
        job = await asyncio.to_thread(state.job_store.get, job_id)
    except Exception:
        logger.exception("Не удалось прочитать задачу")
        return _error(500, "storage_error", "Не удалось прочитать задачу. Попробуйте позже.")
    if job is None:
        return _error(404, "job_not_found", "Задача не найдена.", {"job_id": job_id})
    if job.status == STATUS_FAILED:
        return _error(409, "job_failed", "Задача завершилась ошибкой: результата нет.",
                      {"job_id": job.job_id, "error_code": job.error_code})
    if job.status != STATUS_COMPLETED:
        return _error(409, "job_not_completed", "Задача ещё не завершена.",
                      {"job_id": job.job_id, "status": job.status})

    found = await asyncio.to_thread(_resolve_result, state.settings.output_root, job)
    if found is None:
        return _error(404, "result_not_found", "Файл результата не найден.", {"job_id": job.job_id})
    path, media_type = found
    return _SlotFileResponse(path, media_type=media_type, filename=f"ascii_{job.job_id}{path.suffix.lower()}", slot=slot)
