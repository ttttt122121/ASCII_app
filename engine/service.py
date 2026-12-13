"""Адаптер над движком: единый программный интерфейс запуска конвертации.

Не содержит алгоритмов обработки: только определяет тип входного файла, проверяет ограничения,
выбирает готовую функцию движка (pipeline.run, media.convert_gif_to_mp4, media.convert_video)
и возвращает ConversionResult. Консоль, input() и main.py не используются.

Пример:
    service = ConversionService(Path("jobs"))
    try:
        result = service.convert(Path("cat.jpg"), mode="detailed")
    except ConversionError as err:
        print(err.code, err)          # err.details - словарь с подробностями
    else:
        print(result.output_path, result.result_type, result.metadata)
"""
from __future__ import annotations

import shutil
import time
import uuid
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from PIL import Image, UnidentifiedImageError

from .config import DETAILED, STANDARD, EngineConfig, config_for_mode
from .glyphs import FontError
from .media import (GIF_DEFAULT_DELAY_MS, GIF_MIN_DELAY_MS, ConversionCancelled, GifPlan, MediaError,
                    convert_gif_to_mp4, convert_video, is_animated_gif, probe_video)
from .pipeline import run

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
GIF_SUFFIX = ".gif"
VIDEO_SUFFIX = ".mp4"
MODES = (STANDARD, DETAILED)
MAX_VIDEO_SECONDS = 30.0      # максимальная длительность входного MP4 (строго)


def _gif_seconds(path: Path) -> float:
    """Длительность GIF по тем же правилам задержек кадров, что и в движке."""
    total_ms = 0
    with Image.open(path) as im:
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            delay = int(im.info.get("duration", 0) or 0)
            total_ms += delay if delay >= GIF_MIN_DELAY_MS else GIF_DEFAULT_DELAY_MS
    return total_ms / 1000


def _valid_job_id(job_id: str) -> bool:
    """Только одно имя каталога: без разделителей пути, '..' и абсолютных путей."""
    if not job_id or job_id in (".", "..") or "/" in job_id or "\\" in job_id:
        return False
    candidate = Path(job_id)
    return not candidate.is_absolute() and not candidate.drive


class InputKind(str, Enum):
    PHOTO = "photo"
    STATIC_GIF = "static_gif"
    ANIMATED_GIF = "animated_gif"
    ANIMATED_MP4 = "animated_mp4"      # MP4, обрабатываемый по правилам GIF (так Telegram передаёт GIF-анимации)
    VIDEO = "video"


class ResultType(str, Enum):
    PNG = "png"
    MP4 = "mp4"


class ConversionError(Exception):
    """Ошибка конвертации для вызывающего кода.

    code     - машинно-читаемый код (см. ниже), str(err) - сообщение для пользователя,
    details  - словарь с подробностями (например, длительность и лимит).
    Коды: invalid_job_id, file_not_found, unsupported_format, invalid_mode, video_too_long,
    truncation_required, invalid_image, font_error, media_error, out_of_memory, io_error, internal_error.
    """

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


@dataclass
class ConversionResult:
    output_path: Path
    result_type: ResultType
    input_kind: InputKind
    mode: str                         # фактически применённый режим: "standard" | "detailed"
    job_id: str
    job_dir: Path                     # собственная выходная директория задачи
    elapsed: float                    # секунды
    metadata: dict[str, Any] = field(default_factory=dict)


class ConversionService:
    """Запускает конвертацию; каждая задача пишет в собственную директорию <output_root>/<job_id>/."""

    def __init__(self, output_root: Path | None = None, base_config: EngineConfig | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        base = base_config or EngineConfig()
        self._root = Path(output_root) if output_root is not None else base.output_dir / "jobs"
        self._base = base
        self._log = log or (lambda message: None)

    def convert(self, input_path: Path, mode: str = STANDARD, *, keep_audio: bool = True,
                allow_truncation: bool = False, job_id: str | None = None,
                animation: bool = False) -> ConversionResult:
        """Конвертирует файл.

        mode              - "standard" или "detailed" (анимированный GIF всегда обрабатывается в standard).
        keep_audio        - только для MP4: сохранить (True) или удалить (False) звук.
        allow_truncation  - только для анимированного GIF длиннее лимита: True разрешает обработать
                            первые gif_max_seconds секунд; иначе ConversionError("truncation_required").
        job_id            - необязательный идентификатор задачи: одно имя каталога без '/', '\\', '..'
                            и без абсолютных путей (по умолчанию случайный uuid4); каталог должен быть новым.
        animation         - только для MP4: обработать как GIF-анимацию (standard, без звука, не больше
                            gif_max_seconds, подтверждение обрезки через allow_truncation). Для остальных
                            файлов и обычного видео (по умолчанию) не учитывается.
        """
        path = Path(input_path)
        if mode not in MODES:
            raise ConversionError("invalid_mode", f"Неизвестный режим: {mode!r}. Допустимо: {', '.join(MODES)}.")
        if not path.is_file():
            raise ConversionError("file_not_found", f"Файл не найден: {path}", {"path": str(path)})

        suffix = path.suffix.lower()
        if suffix in PHOTO_SUFFIXES:
            kind = InputKind.PHOTO
        elif suffix == GIF_SUFFIX:
            kind = InputKind.ANIMATED_GIF if is_animated_gif(path) else InputKind.STATIC_GIF
        elif suffix == VIDEO_SUFFIX:
            kind = InputKind.ANIMATED_MP4 if animation else InputKind.VIDEO
        else:
            raise ConversionError("unsupported_format", f"Неподдерживаемый формат файла: {suffix or '(без расширения)'}. "
                                  "Допустимо: JPG, JPEG, PNG, WEBP, GIF, MP4.", {"suffix": suffix})
        if kind in (InputKind.ANIMATED_GIF, InputKind.ANIMATED_MP4) and mode != STANDARD:
            mode = STANDARD                                  # GIF-анимация всегда в стандартном режиме

        job_id = job_id or uuid.uuid4().hex
        if not _valid_job_id(job_id):
            raise ConversionError("invalid_job_id",
                                  f"Недопустимый идентификатор задачи: {job_id!r}. Разрешено только имя каталога "
                                  "без '/', '\\', '..' и абсолютных путей.", {"job_id": job_id})
        root = self._root
        job_dir = root / job_id
        try:
            job_dir.parent.mkdir(parents=True, exist_ok=True)
            if job_dir.resolve().parent != root.resolve():   # страховка: каталог только внутри корня задач
                raise ConversionError("invalid_job_id", f"Каталог задачи вне корня: {job_id!r}", {"job_id": job_id})
            job_dir.mkdir()                                   # без exist_ok: чужие результаты не перезаписываются
        except FileExistsError:
            raise ConversionError("io_error", f"Директория задачи уже существует: {job_dir}", {"job_id": job_id})
        except ConversionError:
            raise
        except OSError as exc:
            raise ConversionError("io_error", f"Не удалось создать директорию задачи: {exc}") from exc

        cfg = config_for_mode(mode, replace(self._base, output_dir=job_dir, write_glyph_stats=False))
        t0 = time.perf_counter()
        try:
            if kind in (InputKind.PHOTO, InputKind.STATIC_GIF):
                out, rtype, meta = self._photo(path, cfg)
            elif kind is InputKind.ANIMATED_GIF:
                out, rtype, meta = self._animated_gif(path, cfg, allow_truncation)
            elif kind is InputKind.ANIMATED_MP4:
                out, rtype, meta = self._animated_mp4(path, cfg, allow_truncation)
            else:
                out, rtype, meta = self._video(path, cfg, keep_audio)
        except ConversionError:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        except BaseException as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            translated = self._translate(exc)
            if translated is exc:
                raise
            raise translated from exc
        return ConversionResult(Path(out), rtype, kind, mode, job_id, job_dir, time.perf_counter() - t0, meta)

    # ------------------------------------------------------------------ сценарии

    def _photo(self, path: Path, cfg: EngineConfig) -> tuple[Path, ResultType, dict]:
        res = run(path, cfg, self._log)
        grid = res.grid
        meta = {"width": grid.out_w, "height": grid.out_h, "cols": grid.cols, "rows": grid.rows,
                "glyph_stats_path": str(res.stats_path) if res.stats_path else None}
        return res.output_path, ResultType.PNG, meta

    def _animated_gif(self, path: Path, cfg: EngineConfig, allow_truncation: bool) -> tuple[Path, ResultType, dict]:
        seconds = _gif_seconds(path)
        plans: list[GifPlan] = []

        def confirm(plan: GifPlan) -> bool:                   # вызывается движком до начала обработки
            plans.append(plan)
            return allow_truncation

        try:
            out = convert_gif_to_mp4(path, cfg, self._log, confirm)
        except ConversionCancelled:
            plan = plans[0]
            raise ConversionError(
                "truncation_required",
                f"GIF длится {plan.source_seconds:.1f} с, максимум {plan.limit_seconds:g} с. "
                "Для обработки первой части повторите вызов с allow_truncation=True.",
                {"source_seconds": plan.source_seconds, "limit_seconds": plan.limit_seconds})
        plan = plans[0] if plans else None
        meta = {"source_seconds": seconds,
                "truncated": plan is not None, "max_seconds": cfg.gif_max_seconds, "audio": False}
        return out, ResultType.MP4, meta

    def _animated_mp4(self, path: Path, cfg: EngineConfig, allow_truncation: bool) -> tuple[Path, ResultType, dict]:
        """MP4 как GIF-анимация: convert_video(animation=True) - H.264 без звука, не больше gif_max_seconds."""
        info = probe_video(path)
        if info.duration > MAX_VIDEO_SECONDS:                # входной MP4 по-прежнему не длиннее 30 секунд
            raise ConversionError("video_too_long",
                                  f"Видео длится {info.duration:.1f} с, максимум {MAX_VIDEO_SECONDS:g} с.",
                                  {"duration_seconds": info.duration, "max_seconds": MAX_VIDEO_SECONDS})
        plans: list[GifPlan] = []

        def confirm(plan: GifPlan) -> bool:                   # вызывается движком, только если видео заметно длиннее лимита
            plans.append(plan)
            return allow_truncation

        try:
            out = convert_video(info, cfg, to_gif=False, log=self._log, confirm=confirm, animation=True)
        except ConversionCancelled:
            plan = plans[0]
            raise ConversionError(
                "truncation_required",
                f"Анимация длится {plan.source_seconds:.1f} с, максимум {plan.limit_seconds:g} с. "
                "Для обработки первой части повторите вызов с allow_truncation=True.",
                {"source_seconds": plan.source_seconds, "limit_seconds": plan.limit_seconds})
        meta = {"source_seconds": info.duration, "truncated": bool(plans), "max_seconds": cfg.gif_max_seconds,
                "audio": False}
        return out, ResultType.MP4, meta

    def _video(self, path: Path, cfg: EngineConfig, keep_audio: bool) -> tuple[Path, ResultType, dict]:
        info = probe_video(path)
        if info.duration > MAX_VIDEO_SECONDS:                # строгий лимит, без допуска
            raise ConversionError("video_too_long",
                                  f"Видео длится {info.duration:.1f} с, максимум {MAX_VIDEO_SECONDS:g} с.",
                                  {"duration_seconds": info.duration, "max_seconds": MAX_VIDEO_SECONDS})
        out = convert_video(info, cfg, to_gif=False, keep_audio=keep_audio, log=self._log)
        meta = {"source_width": info.width, "source_height": info.height, "fps": float(info.fps),
                "duration_seconds": info.duration, "source_had_audio": info.has_audio,
                "audio": info.has_audio and keep_audio}
        return out, ResultType.MP4, meta

    # ------------------------------------------------------------------ ошибки

    @staticmethod
    def _translate(exc: BaseException) -> BaseException:
        if isinstance(exc, FontError):
            return ConversionError("font_error", str(exc))
        if isinstance(exc, MediaError):
            return ConversionError("media_error", str(exc))
        if isinstance(exc, UnidentifiedImageError):
            return ConversionError("invalid_image", f"Файл повреждён или не является изображением: {exc}")
        if isinstance(exc, FileNotFoundError):
            return ConversionError("file_not_found", str(exc))
        if isinstance(exc, MemoryError):
            return ConversionError("out_of_memory", "Не хватило оперативной памяти. Попробуйте файл меньшего размера.")
        if isinstance(exc, OSError):
            return ConversionError("io_error", f"Ошибка чтения/записи файла: {exc}")
        if isinstance(exc, Exception):
            return ConversionError("internal_error", f"Непредвиденная ошибка: {exc}")
        return exc                                                       # KeyboardInterrupt и т.п. не оборачиваются
