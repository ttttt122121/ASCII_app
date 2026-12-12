"""Приём и проверка загружаемых файлов (без привязки к маршрутам FastAPI).

Конвертацию не запускает: только читает поток multipart, держит лимиты размера, проверяет реальное
содержимое файла (Pillow для изображений и GIF, FFprobe через engine.media для MP4) и сохраняет файл
под сгенерированным именем "<upload_id>.<расширение по содержимому>". Имя, расширение и MIME-тип,
присланные клиентом, в проверках и в пути к файлу не участвуют.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

from PIL import Image
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import MultipartParser, parse_options_header

from engine import media
from engine.config import EngineConfig
from engine.media import GIF_DEFAULT_DELAY_MS, GIF_MIN_DELAY_MS, GIF_WARN_TOLERANCE, MediaError, probe_video
from engine.service import MAX_VIDEO_SECONDS

logger = logging.getLogger("ascii_api")

MiB = 1024 * 1024
SNIFF_BYTES = 12            # столько байт нужно, чтобы по сигнатуре выбрать формат и лимит размера
FLUSH_BYTES = 1 * MiB       # на диск пишем крупными блоками, не на каждый кусок сети
MAX_FILENAME_CHARS = 255

EXTENSIONS = {"jpeg": "jpg", "png": "png", "webp": "webp", "gif": "gif", "mp4": "mp4"}
FORMATS_BY_EXTENSION = {ext: fmt for fmt, ext in EXTENSIONS.items()}
UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")          # uuid4().hex, как его выдаёт POST /uploads
# Pillow называет JPEG с блоком MP-формата "MPO" (так бывает у части телефонов): для нас это обычный JPEG.
PILLOW_FORMATS = {"JPEG": "jpeg", "MPO": "jpeg", "PNG": "png", "WEBP": "webp", "GIF": "gif"}
# Бренды ISO-контейнера (ftyp), которые не являются MP4: фото HEIC/AVIF и QuickTime MOV.
NON_MP4_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1",
                  b"avif", b"avis", b"crx ", b"qt  "}


@dataclass(frozen=True)
class UploadLimits:
    image_bytes: int = 15 * MiB                                 # JPG/JPEG, PNG, WEBP
    gif_bytes: int = 20 * MiB
    video_bytes: int = 50 * MiB                                 # MP4
    video_seconds: float = MAX_VIDEO_SECONDS                    # то же значение, что у ConversionService
    animation_seconds: float = EngineConfig().gif_max_seconds   # GIF длиннее требует подтверждения обрезки
    max_pixels: int = 50_000_000                                # защита памяти: кадр не больше 50 МП
    body_overhead: int = 1 * MiB                                # запас на заголовки multipart сверх файла

    @property
    def max_body_bytes(self) -> int:
        return max(self.image_bytes, self.gif_bytes, self.video_bytes) + self.body_overhead


LIMITS = UploadLimits()      # читается при каждом вызове; тесты подменяют его через mock.patch


class UploadError(Exception):
    """Ошибка загрузки с HTTP-статусом, машинным кодом и безопасным для пользователя сообщением."""

    def __init__(self, status: int, code: str, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.details = details or {}


@dataclass
class ReceivedFile:
    path: Path                # временный файл (".<uuid>.partial" в корне загрузок)
    original_filename: str    # очищенное имя только для показа клиенту
    size: int
    detected: str             # формат по сигнатуре: jpeg | png | webp | gif | mp4


@dataclass
class FileInfo:
    file_type: str            # image | animation | video
    format: str               # jpeg | png | webp | gif | mp4 (по содержимому)
    width: int
    height: int
    duration_seconds: float | None
    frame_count: int | None
    has_audio: bool | None
    requires_confirmation: bool

    @property
    def extension(self) -> str:
        return EXTENSIONS[self.format]


# ----------------------------------------------------------------------------- вспомогательное


def sniff_format(head: bytes) -> str | None:
    """Формат по первым байтам; None - не поддерживается. Только для выбора лимита размера: окончательно
    формат подтверждает inspect_file."""
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[4:8] == b"ftyp" and head[8:12] not in NON_MP4_BRANDS:
        return "mp4"
    return None


def size_limit(fmt: str) -> int:
    return {"gif": LIMITS.gif_bytes, "mp4": LIMITS.video_bytes}.get(fmt, LIMITS.image_bytes)


def clean_filename(name: str) -> str:
    """Имя для показа: без каталогов и управляющих символов, не длиннее 255. В путь на диске не попадает."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    base = "".join(ch for ch in base if ch.isprintable()).strip()
    return base[:MAX_FILENAME_CHARS] or "file"


def _too_large(fmt: str) -> UploadError:
    limit = size_limit(fmt)
    return UploadError(413, "file_too_large", f"Файл слишком большой: максимум {limit / MiB:g} МБ для этого типа файлов.",
                       {"max_bytes": limit})


# ----------------------------------------------------------------------------- приём потока


class _PartState:
    """Состояние разбора multipart: события парсера только накапливают данные, решения принимает receive_file."""

    def __init__(self) -> None:
        self.header_name = b""
        self.header_value = b""
        self.headers: dict[bytes, bytes] = {}
        self.found = False          # часть "file" с именем файла встретилась
        self.active = False         # сейчас идёт тело этой части
        self.done = False           # тело части закончилось
        self.filename = ""
        self.pending: list[bytes] = []


def _make_callbacks(st: _PartState) -> dict:
    def on_part_begin() -> None:
        st.headers = {}
        st.header_name = st.header_value = b""

    def on_header_field(data: bytes, start: int, end: int) -> None:
        st.header_name += data[start:end]

    def on_header_value(data: bytes, start: int, end: int) -> None:
        st.header_value += data[start:end]

    def on_header_end() -> None:
        st.headers[st.header_name.lower()] = st.header_value
        st.header_name = st.header_value = b""

    def on_headers_finished() -> None:
        _, params = parse_options_header(st.headers.get(b"content-disposition", b""))
        if params.get(b"name") == b"file" and b"filename" in params:
            if st.found:
                raise UploadError(400, "invalid_request", "Поле file передано несколько раз.")
            st.found = st.active = True
            st.filename = params[b"filename"].decode("utf-8", "replace")

    def on_part_data(data: bytes, start: int, end: int) -> None:
        if st.active:
            st.pending.append(data[start:end])

    def on_part_end() -> None:
        if st.active:
            st.active, st.done = False, True

    return {"on_part_begin": on_part_begin, "on_header_field": on_header_field, "on_header_value": on_header_value,
            "on_header_end": on_header_end, "on_headers_finished": on_headers_finished,
            "on_part_data": on_part_data, "on_part_end": on_part_end}


async def receive_file(stream: AsyncIterator[bytes], content_type: str, dest_dir: Path) -> ReceivedFile:
    """Читает multipart-поток, пишет поле "file" во временный файл в dest_dir и держит лимиты на лету.

    Формат и лимит определяются по первым байтам файла; как только размер превышен, чтение потока
    прекращается (файл целиком не загружается). Остальные поля формы игнорируются. При любой ошибке
    временный файл удаляется. Возвращает ReceivedFile; дальше файл проверяет inspect_file.
    """
    ctype, params = parse_options_header(content_type.encode("latin-1", "replace"))
    boundary = params.get(b"boundary")
    if ctype != b"multipart/form-data" or not boundary:
        raise UploadError(400, "invalid_request", "Ожидается запрос multipart/form-data с полем file.")

    state = _PartState()
    parser = MultipartParser(boundary, _make_callbacks(state))    # размер контролируем сами: парсер лишь обрезает
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest_dir / f".{uuid.uuid4().hex}.partial"

    sink = None
    buf = bytearray()      # до определения формата здесь лежит начало файла, потом - ещё не записанный блок
    total = body = 0
    fmt: str | None = None
    limit = 0
    ok = False
    try:
        async for chunk in stream:
            body += len(chunk)
            if body > LIMITS.max_body_bytes:
                raise UploadError(413, "file_too_large", "Запрос слишком большой.", {"max_bytes": LIMITS.max_body_bytes})
            try:
                parser.write(chunk)
            except MultipartParseError as exc:
                raise UploadError(400, "invalid_request", "Некорректный multipart-запрос.") from exc
            if not state.pending:
                continue
            data = b"".join(state.pending)
            state.pending.clear()
            total += len(data)
            buf += data
            if fmt is None and len(buf) >= SNIFF_BYTES:
                fmt = sniff_format(bytes(buf[:SNIFF_BYTES]))
                if fmt is None:
                    raise UploadError(400, "unsupported_format",
                                      "Неподдерживаемый формат файла. Допустимо: JPG, PNG, WEBP, GIF, MP4.")
                limit = size_limit(fmt)
            if fmt is not None and total > limit:
                raise _too_large(fmt)                    # дальше поток не читаем
            if fmt is not None and len(buf) >= FLUSH_BYTES:
                if sink is None:
                    sink = await asyncio.to_thread(open, tmp, "xb")
                await asyncio.to_thread(sink.write, bytes(buf))
                buf.clear()
        try:
            parser.finalize()
        except MultipartParseError as exc:
            raise UploadError(400, "invalid_request", "Некорректный multipart-запрос.") from exc

        if not state.found:
            raise UploadError(422, "missing_file", "В запросе нет поля file с файлом.")
        if not state.done:
            raise UploadError(400, "invalid_request", "Запрос оборван: файл получен не полностью.")
        if total == 0:
            raise UploadError(400, "invalid_file", "Файл пустой.")
        if fmt is None:                                  # файл короче SNIFF_BYTES
            fmt = sniff_format(bytes(buf))
            if fmt is None:
                raise UploadError(400, "unsupported_format",
                                  "Неподдерживаемый формат файла. Допустимо: JPG, PNG, WEBP, GIF, MP4.")
        if sink is None:
            sink = await asyncio.to_thread(open, tmp, "xb")
        if buf:
            await asyncio.to_thread(sink.write, bytes(buf))
        await asyncio.to_thread(sink.close)
        sink = None
        ok = True
        return ReceivedFile(tmp, clean_filename(state.filename), total, fmt)
    finally:
        if sink is not None:
            sink.close()
        if not ok:
            tmp.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- проверка содержимого


def _invalid(detail: str = "Файл повреждён или не соответствует заявленному формату.") -> UploadError:
    return UploadError(400, "invalid_file", detail)


def _walk_gif(im: Image.Image) -> tuple[int, float]:
    """(число кадров, длительность в секундах) по правилам движка: задержка меньше 20 мс считается 100 мс.
    Каждый кадр декодируется, поэтому повреждение данных обнаруживается здесь же."""
    frames = delay_ms = 0
    try:
        while True:
            im.seek(frames)
            im.load()
            delay = int(im.info.get("duration", 0) or 0)
            delay_ms += delay if delay >= GIF_MIN_DELAY_MS else GIF_DEFAULT_DELAY_MS
            frames += 1
    except EOFError:
        pass
    return frames, delay_ms / 1000


def _inspect_image(path: Path, expected: str) -> FileInfo:
    try:
        with Image.open(path) as im:
            fmt = PILLOW_FORMATS.get(im.format or "")
            if fmt is None:
                raise UploadError(400, "unsupported_format", "Неподдерживаемый формат файла. Допустимо: JPG, PNG, WEBP, GIF, MP4.")
            if fmt != expected:
                raise _invalid()
            width, height = im.size
            if width * height > LIMITS.max_pixels:
                raise UploadError(422, "image_too_large", f"Изображение слишком большое: максимум "
                                  f"{LIMITS.max_pixels / 1e6:g} мегапикселей.", {"max_pixels": LIMITS.max_pixels})
            if fmt == "gif":
                frames, seconds = _walk_gif(im)
                if frames == 1:
                    return FileInfo("image", fmt, width, height, None, 1, None, False)
                return FileInfo("animation", fmt, width, height, round(seconds, 3), frames, None,
                                seconds > LIMITS.animation_seconds + GIF_WARN_TOLERANCE)
            if im.format != "MPO" and getattr(im, "n_frames", 1) > 1:
                raise UploadError(422, "animated_image_not_supported",
                                  "Анимированные PNG и WEBP не поддерживаются: анимацию загрузите как GIF или MP4.")
            im.load()                                    # полное декодирование: обнаруживает обрезанные файлы
            return FileInfo("image", fmt, width, height, None, None, None, False)
    except UploadError:
        raise
    except MemoryError:
        raise
    except Image.DecompressionBombError as exc:
        raise UploadError(422, "image_too_large", "Изображение слишком большое.") from exc
    except (OSError, SyntaxError, ValueError, EOFError, struct.error) as exc:
        logger.info("Файл не прошёл проверку Pillow: %s", exc)
        raise _invalid() from exc


def _inspect_video(path: Path) -> FileInfo:
    try:                                                 # нет FFmpeg - ошибка сервера, а не файла
        media._find_tool("ffprobe", "FFPROBE_PATH")
        media._find_tool("ffmpeg", "FFMPEG_PATH")
    except MediaError as exc:
        logger.error("FFmpeg/FFprobe недоступны: %s", exc)
        raise UploadError(500, "video_check_unavailable", "Проверка видео сейчас недоступна на сервере.") from exc
    try:
        info = probe_video(path)
    except (MediaError, KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        logger.info("Файл не прошёл проверку FFprobe: %s", exc)
        raise _invalid("Видео повреждено или не является MP4.") from exc
    if info.duration > LIMITS.video_seconds:
        raise UploadError(422, "video_too_long",
                          f"Видео длится {info.duration:.1f} с, максимум {LIMITS.video_seconds:g} с. "
                          "Загрузите более короткое видео.",
                          {"duration_seconds": round(info.duration, 3), "max_seconds": LIMITS.video_seconds})
    return FileInfo("video", "mp4", info.width, info.height, round(info.duration, 3), info.frames, info.has_audio, False)


def inspect_file(path: Path, expected: str) -> FileInfo:
    """Проверяет реальное содержимое файла (синхронно; вызывать вне event loop).

    expected - формат по сигнатуре из receive_file. Кроме формата проверяются целостность данных,
    размер кадра, длительность (MP4 до 30 с; GIF считается по задержкам кадров) и число кадров.
    """
    return _inspect_video(path) if expected == "mp4" else _inspect_image(path, expected)


def commit(tmp: Path, dest_dir: Path, upload_id: str, extension: str) -> Path:
    """Перемещает проверенный файл на постоянное место: <корень>/<upload_id>.<расширение по содержимому>.
    Обе части имени генерируются сервером (uuid и расширение из белого списка)."""
    if extension not in EXTENSIONS.values():
        raise ValueError(f"Недопустимое расширение: {extension!r}")
    final = dest_dir / f"{upload_id}.{extension}"
    os.replace(tmp, final)
    return final


def find_upload(upload_root: Path, upload_id: str) -> tuple[Path, str] | None:
    """Ищет сохранённую загрузку: (путь к файлу, формат по расширению, выбранному сервером) или None.
    upload_id проверяется по шаблону uuid4().hex, поэтому в путь не попадут разделители и '..'."""
    if not UPLOAD_ID_RE.fullmatch(upload_id):
        return None
    for ext, fmt in FORMATS_BY_EXTENSION.items():
        path = upload_root / f"{upload_id}.{ext}"
        if path.is_file():
            return path, fmt
    return None
