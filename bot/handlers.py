"""Обработчики Telegram: /start, приём фото, GIF и MP4, выбор детализации, подтверждение обрезки GIF, выдача результата.

Поток: скачать файл из Telegram во временный файл -> POST /uploads -> (обычный MP4: выбор способа вывода «Видео» или «GIF») -> выбор детализации (Standard/Detailed, для каждой
загрузки заново) -> (вопрос про обрезку GIF и MP4-анимации) -> POST /jobs -> опрос GET /jobs/{id} через asyncio.sleep
-> GET /jobs/{id}/result во временный файл -> отправка пользователю. Задача создаётся только после всех выборов.
«Видео» - обычное MP4 со звуком, отправка видео; «GIF» - существующий режим анимации Backend (animation=true: без звука,
не больше 5 секунд, подтверждение обрезки), отправка Telegram Animation. Всё, что выбрано для загрузки, хранится в
PendingConfirmations по upload_id.
Пользователю показываются только тексты из bot.texts; причины ошибок Backend пишутся в лог кодом.
"""
from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from pathlib import Path

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, FSInputFile, InlineKeyboardButton, InlineKeyboardMarkup, Message

from . import texts
from .api_client import RESULT_TOO_BIG, BackendClient, BackendError
from .state import ChatGuard, PendingConfirmations

logger = logging.getLogger("ascii_bot")
router = Router()

TELEGRAM_DOWNLOAD_LIMIT = 20 * 1024 * 1024      # getFile стандартного Bot API
TELEGRAM_UPLOAD_LIMIT = 50 * 1024 * 1024        # отправка файла ботом
POLL_SECONDS = 2.0
JOB_TIMEOUT_SECONDS = 20 * 60
MAX_POLL_ERRORS = 5                             # подряд неудачных опросов, после чего обработка прекращается
DEFAULT_TRUNCATE_SECONDS = 5.0
MODES = {"s": "standard", "d": "detailed"}      # значения callback_data -> mode для POST /jobs
OUTPUTS = {"v": "video", "g": "gif"}            # значения callback_data -> способ вывода обычного MP4

DOCUMENT_MIME = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/gif": ".gif",
                 "video/mp4": ".mp4"}
DOCUMENT_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".mp4"}


# ----------------------------------------------------------------------------- вспомогательное


async def _say(status: Message, text: str, reply_markup: InlineKeyboardMarkup | None = None) -> None:
    """Обновляет служебное сообщение; если его нельзя изменить - отправляет новое."""
    try:
        await status.edit_text(text, reply_markup=reply_markup)
    except TelegramAPIError:
        try:
            await status.answer(text, reply_markup=reply_markup)
        except TelegramAPIError:
            logger.warning("Не удалось отправить сообщение пользователю")


def _confirm_keyboard(upload_id: str, seconds: float) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text=texts.BTN_YES.format(seconds=seconds), callback_data=f"gif:y:{upload_id}"),
        InlineKeyboardButton(text=texts.BTN_NO, callback_data=f"gif:n:{upload_id}")]])


def _mode_keyboard(upload_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text=texts.BTN_STANDARD, callback_data=f"mode:s:{upload_id}"),
        InlineKeyboardButton(text=texts.BTN_DETAILED, callback_data=f"mode:d:{upload_id}")]])


def _output_keyboard(upload_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text=texts.BTN_VIDEO, callback_data=f"out:v:{upload_id}"),
        InlineKeyboardButton(text=texts.BTN_GIF, callback_data=f"out:g:{upload_id}")]])


# ----------------------------------------------------------------------------- команды и приём файлов


@router.message(CommandStart())
@router.message(Command("help"))
async def cmd_start(message: Message) -> None:
    await message.answer(texts.START)


@router.message(F.animation)             # GIF из Telegram приходит как animation (обычно MP4 без звука, до 30 с)
async def on_animation(message: Message, bot: Bot, backend: BackendClient, pending: PendingConfirmations,
                       guard: ChatGuard) -> None:
    # Тип содержимого определяется не по MIME: здесь важно, что файл пришёл именно как анимация. Если Backend
    # увидит в нём MP4, задача будет создана с animation=true (правила GIF); настоящий GIF Backend узнаёт сам.
    # Обычное видео (message.video) и MP4-документ этот признак не получают и остаются обычным MP4.
    anim = message.animation
    suffix = ".gif" if anim.mime_type == "image/gif" else ".mp4"
    await _intake(message, bot, backend, pending, guard, anim.file_id, anim.file_size, suffix, animation=True)


@router.message(F.photo)
async def on_photo(message: Message, bot: Bot, backend: BackendClient, pending: PendingConfirmations,
                   guard: ChatGuard) -> None:
    photo = max(message.photo, key=lambda p: (p.file_size or 0, p.width * p.height))     # самый большой размер
    await _intake(message, bot, backend, pending, guard, photo.file_id, photo.file_size, ".jpg")


@router.message(F.video)
async def on_video(message: Message, bot: Bot, backend: BackendClient, pending: PendingConfirmations,
                   guard: ChatGuard) -> None:
    video = message.video
    await _intake(message, bot, backend, pending, guard, video.file_id, video.file_size, ".mp4")


@router.message(F.document)
async def on_document(message: Message, bot: Bot, backend: BackendClient, pending: PendingConfirmations,
                      guard: ChatGuard) -> None:
    doc = message.document
    suffix = DOCUMENT_MIME.get((doc.mime_type or "").lower())
    if suffix is None:
        ext = Path(doc.file_name or "").suffix.lower()
        suffix = ext if ext in DOCUMENT_SUFFIXES else None
    if suffix is None:
        await message.answer(texts.UNSUPPORTED)
        return
    await _intake(message, bot, backend, pending, guard, doc.file_id, doc.file_size, suffix)


async def _ack(query: CallbackQuery, text: str | None = None, alert: bool = False) -> None:
    """Ответ на нажатие кнопки; устаревший callback-запрос Telegram не должен ломать обработку."""
    try:
        await query.answer(text, show_alert=alert)
    except TelegramAPIError:
        logger.info("Не удалось ответить на callback-запрос")


@router.callback_query(F.data.startswith("out:"))
async def on_output_choice(query: CallbackQuery, pending: PendingConfirmations) -> None:
    """Способ вывода обычного MP4. Задача не создаётся и обработка не занимает чат, поэтому ChatGuard не нужен:
    запись проверяется и заменяется без await между шагами, так что двойное нажатие и чужой callback отсекаются."""
    try:
        _, choice, upload_id = (query.data or "").split(":", 2)
    except ValueError:
        await _ack(query)
        return
    status = query.message
    output = OUTPUTS.get(choice)
    if not isinstance(status, Message) or output is None:
        await _ack(query, texts.CONFIRM_EXPIRED, alert=True)
        return
    item = pending.peek(upload_id, query.from_user.id)           # None: устарел или чужой
    if item is None or not item.awaiting_output or pending.take(upload_id, query.from_user.id) is None:
        await _ack(query, texts.CONFIRM_EXPIRED, alert=True)     # в том числе повторное нажатие
        return
    as_gif = output == "gif"
    pending.add(upload_id, item.user_id, animation=as_gif, needs_truncate=False, output=output,
                send_animation=as_gif)                           # "gif": правила анимации Backend (animation=true)
    await _ack(query)
    await _say(status, texts.MODE_QUESTION, _mode_keyboard(upload_id))


@router.callback_query(F.data.startswith("mode:"))
async def on_mode_choice(query: CallbackQuery, bot: Bot, backend: BackendClient, pending: PendingConfirmations,
                         guard: ChatGuard) -> None:
    try:
        _, choice, upload_id = (query.data or "").split(":", 2)
    except ValueError:
        await _ack(query)
        return
    status = query.message
    mode = MODES.get(choice)
    if not isinstance(status, Message) or mode is None:
        await _ack(query, texts.CONFIRM_EXPIRED, alert=True)
        return
    user_id, chat_id = query.from_user.id, status.chat.id

    # peek -> acquire -> take выполняются без await между ними (см. on_gif_confirmation). Если чат занят,
    # запись остаётся, и кнопку можно нажать ещё раз; повторное нажатие после take получает "запрос устарел".
    item = pending.peek(upload_id, user_id)
    if item is None or item.mode is not None or item.awaiting_output:   # устарел, чужой, режим выбран или нет способа вывода
        await _ack(query, texts.CONFIRM_EXPIRED, alert=True)
        return
    if not guard.acquire(chat_id):
        await _ack(query, texts.BUSY, alert=True)
        return
    if pending.take(upload_id, user_id) is None:                 # недостижимо после peek; страховка
        guard.release(chat_id)
        await _ack(query, texts.CONFIRM_EXPIRED, alert=True)
        return
    try:
        await _ack(query)
        limit: float | None = None
        if item.needs_truncate:                                  # GIF длиннее лимита: сначала согласие на обрезку
            limit = item.truncate_seconds or DEFAULT_TRUNCATE_SECONDS
        else:
            limit = await _run_job(status, backend, upload_id, mode=mode, animation=item.animation,
                                   confirm_truncate=False, keep_audio=item.output != "gif",
                                   send_animation=item.send_animation)
        if limit is not None:                                    # задача ещё не создана: ждём ответа об обрезке
            pending.add(upload_id, user_id, animation=item.animation, needs_truncate=True, mode=mode,
                        truncate_seconds=limit, output=item.output, send_animation=item.send_animation)
            await _say(status, texts.confirm_question(limit), _confirm_keyboard(upload_id, limit))
    finally:
        guard.release(chat_id)


@router.callback_query(F.data.startswith("gif:"))
async def on_gif_confirmation(query: CallbackQuery, bot: Bot, backend: BackendClient, pending: PendingConfirmations,
                              guard: ChatGuard) -> None:
    try:
        _, answer, upload_id = (query.data or "").split(":", 2)
    except ValueError:
        await _ack(query)
        return
    status = query.message
    if not isinstance(status, Message) or answer not in ("y", "n"):
        await _ack(query, texts.CONFIRM_EXPIRED, alert=True)
        return
    user_id, chat_id = query.from_user.id, status.chat.id

    if answer == "n":
        item = pending.peek(upload_id, user_id)
        if item is None or item.mode is None or pending.take(upload_id, user_id) is None:
            await _ack(query, texts.CONFIRM_EXPIRED, alert=True)
            return
        await _ack(query)
        await _say(status, texts.DECLINED)
        return

    # Согласие. Три шага ниже выполняются без await между ними, поэтому в однопоточном event loop их не может
    # прервать другое нажатие: подтверждение проверяется, затем занимается чат, и только потом подтверждение
    # удаляется. Если чат занят, подтверждение остаётся, и пользователь может нажать кнопку ещё раз.
    item = pending.peek(upload_id, user_id)
    if item is None or item.mode is None:                        # устарел или режим ещё не выбран
        await _ack(query, texts.CONFIRM_EXPIRED, alert=True)
        return
    if not guard.acquire(chat_id):
        await _ack(query, texts.BUSY, alert=True)
        return
    if pending.take(upload_id, user_id) is None:                 # недостижимо после peek; страховка
        guard.release(chat_id)
        await _ack(query, texts.CONFIRM_EXPIRED, alert=True)
        return
    try:
        await _ack(query)
        await _run_job(status, backend, upload_id, mode=item.mode, animation=item.animation, confirm_truncate=True,
                       keep_audio=item.output != "gif", send_animation=item.send_animation)
    finally:
        guard.release(chat_id)


@router.message()
async def on_other(message: Message) -> None:
    await message.answer(texts.NOT_A_FILE)


# ----------------------------------------------------------------------------- обработка


async def _intake(message: Message, bot: Bot, backend: BackendClient, pending: PendingConfirmations,
                  guard: ChatGuard, file_id: str, file_size: int | None, suffix: str, *,
                  animation: bool = False) -> None:
    if file_size is not None and file_size > TELEGRAM_DOWNLOAD_LIMIT:
        await message.answer(texts.TOO_BIG_TELEGRAM)
        return
    chat_id = message.chat.id
    if not guard.acquire(chat_id):
        await message.answer(texts.BUSY)
        return
    try:
        status = await message.answer(texts.DOWNLOADING)
        upload = await _download_and_upload(bot, backend, status, file_id, suffix)
        if upload is None:
            return
        # Вопрос о детализации задаётся для каждой загрузки; задача создаётся только после выбора режима
        # (on_mode_choice) и, для длинных GIF и MP4-анимаций, после согласия на обрезку (on_gif_confirmation).
        # Признак animation нужен лишь для MP4: настоящий GIF и обычное видео его не получают.
        as_animation = animation and upload.get("format") == "mp4"
        seconds = upload.get("max_processing_seconds") or DEFAULT_TRUNCATE_SECONDS
        needs_truncate = bool(upload.get("requires_confirmation"))
        # Обычный MP4 (видео или документ; не Telegram-анимация) сначала спрашивает способ вывода. Исходные GIF
        # и Telegram-анимации выбора не получают: результат - MP4 без звука, отправляется как Telegram Animation.
        is_regular_mp4 = (not as_animation and upload.get("format") == "mp4"
                          and upload.get("file_type") == "video")
        send_animation = as_animation or upload.get("file_type") == "animation"
        pending.add(upload["upload_id"], message.from_user.id if message.from_user else chat_id,
                    animation=as_animation, needs_truncate=needs_truncate,
                    truncate_seconds=seconds if needs_truncate else None,
                    awaiting_output=is_regular_mp4, send_animation=send_animation)
        if is_regular_mp4:
            await _say(status, texts.OUTPUT_QUESTION, _output_keyboard(upload["upload_id"]))
        else:
            await _say(status, texts.MODE_QUESTION, _mode_keyboard(upload["upload_id"]))
    except Exception:
        logger.exception("Непредвиденная ошибка обработки файла")
        try:
            await message.answer(texts.GENERIC_ERROR)
        except TelegramAPIError:
            pass
    finally:
        guard.release(chat_id)


async def _download_and_upload(bot: Bot, backend: BackendClient, status: Message, file_id: str,
                               suffix: str) -> dict | None:
    """Telegram -> временный файл -> POST /uploads. При ошибке сообщает пользователю и возвращает None."""
    with tempfile.TemporaryDirectory(prefix="ascii_bot_") as tmp:
        src = Path(tmp) / f"input{suffix}"
        try:
            await bot.download(file_id, destination=src)
        except TelegramBadRequest as exc:
            too_big = "too big" in str(exc).lower()
            logger.info("Telegram не отдал файл: %s", "too big" if too_big else "bad request")
            await _say(status, texts.TOO_BIG_TELEGRAM if too_big else texts.DOWNLOAD_FAILED)
            return None
        except (TelegramAPIError, OSError, asyncio.TimeoutError):
            logger.warning("Не удалось скачать файл из Telegram")
            await _say(status, texts.DOWNLOAD_FAILED)
            return None
        try:
            return await backend.upload(src, src.name)
        except BackendError as err:
            logger.info("Backend отклонил загрузку: %s", err.code)
            await _say(status, texts.backend_error_text(err.code))
            return None


async def _run_job(status: Message, backend: BackendClient, upload_id: str, *, mode: str, confirm_truncate: bool,
                   animation: bool = False, keep_audio: bool = True, send_animation: bool = False) -> float | None:
    """POST /jobs -> опрос статуса -> результат пользователю.

    Возвращает None, если обработка выполнена или завершилась сообщением об ошибке. Возвращает лимит в секундах,
    если Backend потребовал согласия на обрезку (truncation_required): задача при этом не создана, и вызывающий код
    должен задать вопрос пользователю. Так MP4-анимация без заранее известной длительности попадает под правило 5 секунд.
    """
    try:
        job = await backend.create_job(upload_id, mode=mode, keep_audio=keep_audio, confirm_truncate=confirm_truncate,
                                       animation=animation)
    except BackendError as err:
        if err.code == "truncation_required" and not confirm_truncate:
            limit = err.details.get("limit_seconds")
            return float(limit) if isinstance(limit, (int, float)) and limit > 0 else DEFAULT_TRUNCATE_SECONDS
        logger.info("Backend отклонил создание задачи: %s", err.code)
        await _say(status, texts.backend_error_text(err.code))
        return None
    job_id = job["job_id"]
    logger.info("Создана задача %s", job_id)
    await _say(status, texts.QUEUED)

    final = await _wait_for_job(backend, status, job_id)
    if final is None:
        return None
    if final.get("status") != "completed":
        logger.info("Задача %s завершилась ошибкой: %s", job_id, final.get("error_code"))
        await _say(status, texts.job_error_text(final.get("error_code")))
        return None
    await _deliver(status, backend, job_id, send_animation=send_animation)
    return None


async def _wait_for_job(backend: BackendClient, status: Message, job_id: str) -> dict | None:
    """Опрашивает задачу до completed/failed. None - ошибка или таймаут (пользователь уже уведомлён)."""
    deadline = time.monotonic() + JOB_TIMEOUT_SECONDS
    errors = 0
    announced_running = False
    while time.monotonic() < deadline:
        try:
            job = await backend.get_job(job_id)
            errors = 0
        except BackendError as err:
            errors += 1
            logger.warning("Опрос задачи %s не удался: %s", job_id, err.code)
            if err.status == 404 or errors >= MAX_POLL_ERRORS:
                await _say(status, texts.backend_error_text(err.code))
                return None
            await asyncio.sleep(POLL_SECONDS)
            continue
        state = job.get("status")
        if state in ("completed", "failed", "cancelled"):
            return job if state != "cancelled" else {"status": "failed", "error_code": "cancelled"}
        if state == "running" and not announced_running:
            announced_running = True
            await _say(status, texts.RUNNING)
        await asyncio.sleep(POLL_SECONDS)
    logger.warning("Задача %s: превышено время ожидания", job_id)
    await _say(status, texts.TIMEOUT)
    return None


def _diag_media(name: str, obj: object) -> str:
    """ВРЕМЕННАЯ диагностика: тип и технические поля медиа-объекта ответа Telegram (без file_id и содержимого)."""
    if obj is None:
        return f"{name}=None"
    fields = {k: getattr(obj, k, None) for k in ("mime_type", "width", "height", "duration", "file_size")}
    return f"{name}={type(obj).__name__}({', '.join(f'{k}={v}' for k, v in fields.items())})"


def _diag_reply(label: str, job_id: str, sent: object) -> None:
    """ВРЕМЕННАЯ диагностика: что Telegram вернул в Message после отправки. Любая ошибка здесь не влияет на работу."""
    try:
        logger.info("DIAG reply %s job=%s message_id=%s %s %s %s", label, job_id, getattr(sent, "message_id", None),
                    _diag_media("animation", getattr(sent, "animation", None)),
                    _diag_media("video", getattr(sent, "video", None)),
                    _diag_media("document", getattr(sent, "document", None)))
    except Exception:
        logger.warning("DIAG: не удалось описать ответ Telegram")


async def _deliver(status: Message, backend: BackendClient, job_id: str, *, send_animation: bool = False) -> None:
    with tempfile.TemporaryDirectory(prefix="ascii_bot_") as tmp:
        dest = Path(tmp) / "result"
        try:
            media_type = await backend.download_result(job_id, dest, max_bytes=TELEGRAM_UPLOAD_LIMIT)
        except BackendError as err:
            logger.warning("Не удалось скачать результат задачи %s: %s", job_id, err.code)
            await _say(status, texts.RESULT_TOO_BIG if err.code == RESULT_TOO_BIG
                       else texts.backend_error_text(err.code))
            return
        try:
            logger.info("DIAG deliver job=%s send_animation=%s media_type=%s size_bytes=%s filename=%s", job_id,
                        send_animation, media_type, dest.stat().st_size if dest.exists() else None,
                        "ascii.mp4" if media_type == "video/mp4" else "ascii.png")      # ВРЕМЕННО
            if media_type == "video/mp4" and send_animation:     # результат без звука: GIF-сценарии
                sent = await status.answer_animation(FSInputFile(dest, filename="ascii.mp4"))
                _diag_reply("answer_animation", job_id, sent)                           # ВРЕМЕННО
            elif media_type == "video/mp4":
                sent = await status.answer_video(FSInputFile(dest, filename="ascii.mp4"), supports_streaming=True)
                _diag_reply("answer_video", job_id, sent)                               # ВРЕМЕННО
            else:       # PNG отправляется документом: без сжатия и ограничений sendPhoto на размер и пропорции
                await status.answer_document(FSInputFile(dest, filename="ascii.png"))
        except TelegramAPIError:
            logger.warning("Telegram не принял результат задачи %s", job_id)
            await _say(status, texts.GENERIC_ERROR)
            return
    await _say(status, texts.DONE)
