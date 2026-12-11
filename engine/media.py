"""Анимированные GIF и видео MP4: каждый кадр проходит через обычный ASCII Engine.

Сетка символов, размер шрифта и размер кадра определяются один раз по первому кадру
и дальше не меняются. Кадры обрабатываются независимо друг от друга и по одному
(с небольшим ограниченным конвейером), поэтому видео целиком в память не загружается.
FFmpeg и FFprobe запускаются как отдельные программы через subprocess без shell.
"""
from __future__ import annotations

import heapq
import io
import json
import math
import os
import shutil
import statistics
import struct
import subprocess
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import chain, islice
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
from PIL import Image

from .config import STANDARD, EngineConfig, config_for_mode, output_tag
from .gifenc import GifPalette, GifWriter
from .pipeline import plan_animation, render_frame

Log = Callable[[str], None]

SCAN_TIMEOUT = 600.0   # секунд на чтение меток времени; при превышении выбирается безопасный путь VFR

FFMPEG_DOWNLOAD_HINT = (
    "Где взять: https://ffmpeg.org/download.html (для Windows - сборки gyan.dev или BtbN, "
    "полная сборка 'full' или 'essentials').\n"
    "После установки добавьте папку bin (где лежат ffmpeg.exe и ffprobe.exe) в переменную PATH "
    "и откройте терминал заново. Либо задайте путь к программе переменной окружения "
    "FFMPEG_PATH / FFPROBE_PATH (путь к .exe или к папке bin)."
)


class MediaError(RuntimeError):
    """Ошибка обработки GIF/видео (понятное пользователю сообщение)."""


class ConversionCancelled(Exception):
    """Конвертация отменена до начала обработки (confirm вернул False). Файлы не создаются."""


# GIF -> GIF записывается новым кодировщиком (engine/gifenc.py): общая палитра, прозрачная дельта, допуск.
GIF_PALETTE_COLORS = 256
GIF_PALETTE_SAMPLES = 12      # палитра строится не более чем по стольким равномерно выбранным кадрам
GIF_TOLERANCE = 8             # допуск изменения цвета (макс. разница канала), см. GifWriter

# Предупреждение об обрезке показывается, только если источник длиннее лимита больше чем на эту
# величину (один кадр GIF при 20 кадрах/с): ролик "на 5 секунд" с частотой 29.97 длится 5.005 с.
# Результат при этом всё равно ограничивается ровно лимитом.
GIF_WARN_TOLERANCE = 0.05


@dataclass
class GifPlan:
    """Что будет сделано с источником; передаётся в confirm() перед началом обработки."""

    source_seconds: float
    output_seconds: float
    limit_seconds: float
    truncated: bool          # True: источник заметно длиннее лимита, обрабатывается только его начало


def _gif_plan(source_seconds: float, cfg: EngineConfig) -> GifPlan:
    limit = cfg.gif_max_seconds
    return GifPlan(source_seconds, min(source_seconds, limit), limit, source_seconds > limit + GIF_WARN_TOLERANCE)


def _limit_durations(durations_ms: list[int], limit_ms: int) -> list[int]:
    """Длительности кадров, суммарно не больше limit_ms; последний кадр при необходимости сокращается."""
    out, total = [], 0
    for d in durations_ms:
        if total >= limit_ms:
            break
        d = min(d, limit_ms - total)
        out.append(d)
        total += d
    return out


# ----------------------------------------------------------------------------- общие утилиты


def _worker_count(cfg: EngineConfig) -> int:
    return cfg.workers if cfg.workers > 0 else max(1, min(4, os.cpu_count() or 1))


def _ordered_map(fn: Callable, items: Iterable, workers: int) -> Iterator:
    """fn(item) в потоках, результаты строго в порядке items; в работе не более 2*workers кадров."""
    if workers <= 1:
        for item in items:
            yield fn(item)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: deque = deque()
        try:
            for item in items:
                pending.append(pool.submit(fn, item))
                if len(pending) >= workers * 2:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


class _Progress:
    def __init__(self, total: int | None, log: Log, label: str) -> None:
        self.total = total
        self.log = log
        self.label = label
        self.done = 0
        self.next_pct = 5

    def tick(self) -> None:
        self.done += 1
        if self.total:
            pct = min(100, self.done * 100 // self.total)
            if pct >= self.next_pct:
                self.log(f"      {self.label}: {self.done}/{self.total} ({pct}%)")
                self.next_pct = pct - pct % 5 + 5
        elif self.done % 50 == 0:
            self.log(f"      {self.label}: {self.done}")


def _paths(cfg: EngineConfig, src: Path, ext: str, suffix: str = "") -> tuple[Path, Path]:
    """(итоговый путь, временный путь рядом с ним). Итоговый файл появляется только при успехе."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    tag = output_tag(cfg) + suffix
    return cfg.output_dir / f"{src.stem}_ascii{tag}{ext}", cfg.output_dir / f".{src.stem}_ascii{tag}.partial{ext}"


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _quantize(img: Image.Image) -> Image.Image:
    """Адаптивная палитра на 256 цветов для кадра GIF, без дизеринга (текст остаётся чистым)."""
    return img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def _gif_pixel_cap(cfg: EngineConfig, frames: int) -> int:
    """Лимит пикселей кадра GIF.

    Запись через Pillow держит все кадры в памяти до конца, поэтому лимит зависит от числа
    кадров. Потоковая запись (детализированный режим) от числа кадров не зависит.
    """
    if cfg.gif_stream_writer:
        return int(cfg.anim_gif_max_pixels)
    by_memory = cfg.anim_gif_memory_budget // max(1, frames)
    return int(max(cfg.anim_gif_min_pixels, min(cfg.anim_gif_max_pixels, by_memory)))


class _GifStreamWriter:
    """Потоковая запись GIF: кадр кодируется (LZW - кодировщиком Pillow) и сразу пишется в файл.

    Память не зависит от числа кадров: держатся только текущий и предыдущий кадры.
    Каждый кадр пишется как область изменений (bbox) с собственной палитрой; полностью
    одинаковые подряд идущие кадры объединяются с суммированием длительности. Длительности
    хранятся в сотых долях секунды, как в формате GIF.
    """

    MAX_DELAY = 65535

    def __init__(self, path: Path, width: int, height: int, loop: int | None) -> None:
        self.width, self.height = width, height
        self.frames_in = 0
        self.frames_out = 0
        self._prev: np.ndarray | None = None
        self._pending: list | None = None     # [left, top, w, h, palette, lzw, interlace_flag, delay]
        self._fh = open(path, "wb")
        self._fh.write(b"GIF89a" + struct.pack("<HHBBB", width, height, 0x00, 0, 0))
        if loop is not None:
            self._fh.write(b"\x21\xff\x0bNETSCAPE2.0\x03\x01" + struct.pack("<H", loop) + b"\x00")

    @staticmethod
    def _encode(indexed: Image.Image) -> tuple[bytes, bytes, int]:
        """(палитра, данные LZW с подблоками, флаг чересстрочности) для P-изображения."""
        buf = io.BytesIO()
        indexed.save(buf, format="GIF", interlace=False)
        data = buf.getvalue()
        if data[:6] not in (b"GIF87a", b"GIF89a"):
            raise MediaError("Кодировщик GIF вернул неожиданные данные.")
        pos, global_table = 13, b""
        if data[10] & 0x80:
            size = 3 * 2 ** ((data[10] & 7) + 1)
            global_table, pos = data[pos:pos + size], pos + size
        while True:
            block = data[pos]
            if block == 0x21:                         # расширение: пропускаем
                pos += 2
                while data[pos]:
                    pos += data[pos] + 1
                pos += 1
            elif block == 0x2C:                       # описатель изображения
                flags = data[pos + 9]
                pos += 10
                palette = global_table
                if flags & 0x80:
                    size = 3 * 2 ** ((flags & 7) + 1)
                    palette, pos = data[pos:pos + size], pos + size
                start = pos
                pos += 1                              # минимальный размер кода LZW
                while data[pos]:
                    pos += data[pos] + 1
                pos += 1
                return palette, data[start:pos], flags & 0x40
            else:
                raise MediaError("Неожиданная структура GIF от кодировщика.")

    def add(self, rgb: np.ndarray, indexed: Image.Image, delay: int) -> None:
        """rgb - итоговый кадр (H, W, 3) uint8; indexed - тот же кадр в палитре; delay - в сотых долях с."""
        self.frames_in += 1
        delay = max(0, min(int(delay), self.MAX_DELAY))
        box = (0, 0, self.width, self.height)
        if self._prev is not None:
            diff = (rgb != self._prev).any(axis=2)
            if not diff.any():
                if self._pending[7] + delay <= self.MAX_DELAY:
                    self._pending[7] += delay         # такой же кадр: продлеваем предыдущий
                    return
                box = (0, 0, 1, 1)                    # слишком долгий кадр: запись из одного пикселя
            else:
                ys = np.flatnonzero(diff.any(axis=1))
                xs = np.flatnonzero(diff.any(axis=0))
                box = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
        self._prev = rgb
        crop = indexed if box == (0, 0, self.width, self.height) else indexed.crop(box)
        palette, lzw, interlace = self._encode(crop)
        self._flush()
        self._pending = [box[0], box[1], box[2] - box[0], box[3] - box[1], palette, lzw, interlace, delay]

    def _flush(self) -> None:
        if self._pending is None:
            return
        left, top, w, h, palette, lzw, interlace, delay = self._pending
        size_bits = (len(palette) // 3).bit_length() - 2
        self._fh.write(b"\x21\xf9\x04\x04" + struct.pack("<H", delay) + b"\x00\x00")
        self._fh.write(b"\x2c" + struct.pack("<HHHH", left, top, w, h) + bytes([0x80 | interlace | size_bits]))
        self._fh.write(palette)
        self._fh.write(lzw)
        self.frames_out += 1
        self._pending = None

    def finish(self) -> None:
        self._flush()
        self._fh.write(b"\x3b")
        self._fh.close()

    def abort(self) -> None:
        if not self._fh.closed:
            self._fh.close()


def _write_gif(
    frames: Iterable[Image.Image],
    cfg: EngineConfig,
    grid,
    glyphs,
    black_threshold: float,
    tmp: Path,
    duration,
    loop: int | None,
    total: int | None,
    log: Log,
) -> None:
    """Обрабатывает кадры (в потоках, по порядку) и пишет GIF во временный файл."""
    if cfg.gif_stream_writer:
        _write_gif_stream(frames, cfg, grid, glyphs, black_threshold, tmp, duration, loop, total, log)
        return
    progress = _Progress(total, log, "кадры")

    def work(img: Image.Image) -> Image.Image:
        return _quantize(render_frame(img, grid, glyphs, cfg, black_threshold))

    results = _ordered_map(work, frames, _worker_count(cfg))

    def counted() -> Iterator[Image.Image]:
        for item in results:
            progress.tick()
            yield item
        log("      запись GIF...")

    stream = counted()
    first = next(stream, None)
    if first is None:
        raise MediaError("В файле не найдено ни одного кадра.")
    extra = {} if loop is None else {"loop": loop}
    first.save(tmp, format="GIF", save_all=True, append_images=stream, duration=duration, **extra)


def _write_gif_stream(
    frames: Iterable[Image.Image],
    cfg: EngineConfig,
    grid,
    glyphs,
    black_threshold: float,
    tmp: Path,
    duration,
    loop: int | None,
    total: int | None,
    log: Log,
) -> None:
    """Потоковая запись GIF: память не растёт с числом кадров (в отличие от записи через Pillow)."""
    progress = _Progress(total, log, "кадры")

    def work(img: Image.Image):
        rendered = render_frame(img, grid, glyphs, cfg, black_threshold)
        return np.asarray(rendered), _quantize(rendered)

    writer = _GifStreamWriter(tmp, grid.out_w, grid.out_h, loop)
    try:
        for i, (rgb, indexed) in enumerate(_ordered_map(work, frames, _worker_count(cfg))):
            ms = duration[i] if isinstance(duration, (list, tuple)) else duration
            writer.add(rgb, indexed, int(ms / 10))
            progress.tick()
        if writer.frames_in == 0:
            raise MediaError("В файле не найдено ни одного кадра.")
        log("      запись GIF...")
        writer.finish()
    except BaseException:
        writer.abort()
        raise
    if writer.frames_out != writer.frames_in:
        log(f"      одинаковые подряд кадры объединены: {writer.frames_in} -> {writer.frames_out} "
            "(длительность сохранена)")


# ----------------------------------------------------------------------------- GIF


def is_animated_gif(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            return im.format == "GIF" and getattr(im, "n_frames", 1) > 1
    except OSError:
        return False


def _gif_rgb(im: Image.Image) -> Image.Image:
    """Текущий кадр GIF как RGB. Pillow сам применяет палитры, disposal и композицию;
    прозрачность заменяется чёрным фоном, как и у фотографий."""
    if im.mode == "RGBA" or "transparency" in im.info:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return im.convert("RGB")


def convert_gif(path: Path, cfg: EngineConfig | None = None, log: Log = print,
                confirm: Callable[[GifPlan], bool] | None = None) -> Path:
    """GIF -> GIF. Всегда стандартный режим; длительность результата не больше cfg.gif_max_seconds.

    confirm(plan) вызывается до начала обработки и только если источник заметно длиннее лимита;
    False отменяет конвертацию (ConversionCancelled, файлы не создаются). Движок сам ничего не спрашивает.
    """
    cfg = config_for_mode(STANDARD, cfg or EngineConfig())      # GIF не использует детализированный режим
    path = Path(path)
    t0 = time.perf_counter()
    log("Обнаружен формат: анимированный GIF")
    out = tmp = None
    try:
        with Image.open(path) as im:
            n = getattr(im, "n_frames", 1)
            if n < 2:
                raise MediaError("Этот GIF не анимирован.")
            loop = im.info.get("loop")
            durations = []
            for i in range(n):
                im.seek(i)
                durations.append(int(im.info.get("duration", 0) or 0))

            limit_ms = int(round(cfg.gif_max_seconds * 1000))
            plan = _gif_plan(sum(durations) / 1000, cfg)
            if plan.truncated and confirm is not None and not confirm(plan):
                raise ConversionCancelled("Конвертация отменена.")
            out, tmp = _paths(cfg, path, ".gif")          # файлы создаются только после подтверждения

            if sum(durations) > limit_ms:                  # граница лимита: последний кадр сокращается
                durations = _limit_durations(durations, limit_ms)
            m = len(durations)
            im.seek(0)
            first = _gif_rgb(im)
            log(f"      кадров: {n}, размер {im.width}x{im.height}, "
                f"длительность {plan.source_seconds:.2f} с")
            if m < n or sum(durations) / 1000 < plan.source_seconds:
                log(f"      обрабатываются первые {sum(durations) / 1000:.2f} с (лимит {cfg.gif_max_seconds:g} с): "
                    f"{m} кадров из {n}")

            log("[1/3] Планирование сетки по первому кадру")
            acfg, grid, glyphs, black_thr = plan_animation(first, cfg, _gif_pixel_cap(cfg, m), log)
            workers = _worker_count(acfg)

            def render(img: Image.Image) -> np.ndarray:
                return np.asarray(render_frame(img, grid, glyphs, acfg, black_thr))

            # Общая палитра: отрисовываются только выбранные кадры (не больше GIF_PALETTE_SAMPLES), в памяти
            # остаются лишь они. Кадры исходника читаются по индексу, поэтому остальные не хранятся.
            picks = sorted(set(np.linspace(0, m - 1, min(GIF_PALETTE_SAMPLES, m)).round().astype(int).tolist()))
            log(f"[2/3] Построение общей палитры по {len(picks)} кадрам")

            def sample_frames() -> Iterator[Image.Image]:
                for i in picks:
                    im.seek(i)
                    yield _gif_rgb(im)

            palette = GifPalette.build(list(_ordered_map(render, sample_frames(), workers)),
                                       colors=GIF_PALETTE_COLORS, max_samples=GIF_PALETTE_SAMPLES)

            # Основной проход: кадры читаются, отрисовываются и отображаются на палитру в потоках (по порядку),
            # запись - последовательно. Длительности GIF хранятся в сотых долях секунды.
            log("[3/3] Обработка и запись кадров")
            progress = _Progress(m, log, "кадры")
            cs = [d // 10 for d in durations]

            def frames() -> Iterator[tuple[Image.Image, int]]:
                im.seek(0)
                for i in range(m):
                    if i:
                        im.seek(i)
                    yield _gif_rgb(im), cs[i]

            def work(item: tuple[Image.Image, int]) -> tuple[np.ndarray, int]:
                return palette.map(render(item[0])), item[1]

            with GifWriter(tmp, grid.out_w, grid.out_h, palette, loop=loop, tolerance=GIF_TOLERANCE) as gif:
                for idx, delay in _ordered_map(work, frames(), workers):
                    gif.add_indexed(idx, delay)
                    progress.tick()
            if gif.frames_out != gif.frames_in:
                log(f"      одинаковые подряд кадры объединены: {gif.frames_in} -> {gif.frames_out} "
                    "(длительность сохранена)")
        os.replace(tmp, out)
    except BaseException:
        if tmp is not None:
            _remove(tmp)
        raise
    log(f"Готово за {time.perf_counter() - t0:.1f} с.")
    log(f"Результат: {out}")
    return out


# ----------------------------------------------------------------------------- FFmpeg

# Задержка GIF 0 или 1/100 с: браузеры и просмотрщики показывают такой кадр 100 мс.
# В MP4 берётся то же значение, иначе кадр пропал бы или анимация ускорилась.
GIF_MIN_DELAY_MS = 20
GIF_DEFAULT_DELAY_MS = 100


def _missing_text(name: str) -> str:
    return (f"Не найден {name}. Он нужен для чтения и записи видео MP4 "
            f"(FFmpeg устанавливается отдельно от программы).\n{FFMPEG_DOWNLOAD_HINT}")


def _find_tool(name: str, env_var: str) -> str:
    env = os.environ.get(env_var)
    if env:
        p = Path(env.strip('"'))
        if p.is_dir():
            p = p / (name + (".exe" if os.name == "nt" else ""))
        if p.is_file():
            return str(p)
        raise MediaError(f"Переменная {env_var} указывает на несуществующий файл: {env}\n{FFMPEG_DOWNLOAD_HINT}")
    found = shutil.which(name)
    if found:
        return found
    raise MediaError(_missing_text(name))


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"Программа {Path(cmd[0]).name} не ответила за {timeout:.0f} с.") from exc
    except OSError as exc:
        raise MediaError(f"Не удалось запустить {cmd[0]}: {exc}") from exc


def _text(data: bytes | None, tail: int = 1200) -> str:
    return (data or b"").decode("utf-8", errors="replace").strip()[-tail:]


def _frac(value) -> Fraction:
    try:
        f = Fraction(str(value))
        return f if f > 0 else Fraction(0)
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


class _PtsScan:
    """Потоковая статистика меток времени кадров без хранения всего списка.

    Метки приходят в порядке декодирования (из-за B-кадров не по возрастанию), поэтому
    они проходят через небольшую кучу и выдаются по возрастанию. В памяти остаются
    только куча (WINDOW), первые REF интервалов для опорного значения и счётчики.
    """

    WINDOW = 64      # выдерживаемая глубина переупорядочивания кадров
    REF = 256        # по стольким первым интервалам берётся опорный (медианный) интервал
    ODD_TOLERANCE = 0.25   # интервал "нестандартный", если отличается от опорного более чем на 25%
    ODD_SHARE = 0.01       # VFR, если нестандартных интервалов больше 1%

    def __init__(self) -> None:
        self._heap: list[tuple[float, float]] = []
        self._ref: list[float] | None = []
        self._median = 0.0
        self.count = 0
        self.missing = 0       # пакеты без метки времени
        self.diffs = 0
        self.odd = 0
        self.disorder = 0      # нарушения порядка глубже окна (метки недостоверны)
        self.first: float | None = None
        self.last: float | None = None
        self.last_dur = 0.0

    def add(self, pts: float, dur: float) -> None:
        heapq.heappush(self._heap, (pts, dur))
        if len(self._heap) > self.WINDOW:
            self._emit(*heapq.heappop(self._heap))

    def finish(self) -> None:
        while self._heap:
            self._emit(*heapq.heappop(self._heap))
        if self._ref:
            self._set_reference()

    def _is_odd(self, d: float) -> bool:
        return abs(d - self._median) > self.ODD_TOLERANCE * self._median

    def _set_reference(self) -> None:
        self._median = statistics.median(self._ref)
        if self._median > 0:
            self.odd += sum(1 for d in self._ref if self._is_odd(d))
        self._ref = None

    def _emit(self, t: float, dur: float) -> None:
        self.count += 1
        if self.first is None:
            self.first = t
        if self.last is not None:
            d = t - self.last
            if d < 0:
                self.disorder += 1
            else:
                self.diffs += 1
                if self._ref is not None:
                    self._ref.append(d)
                    if len(self._ref) >= self.REF:
                        self._set_reference()
                elif self._median > 0 and self._is_odd(d):
                    self.odd += 1
        self.last = t
        self.last_dur = dur

    @property
    def median(self) -> float:
        return self._median

    @property
    def reliable(self) -> bool:
        total = self.count + self.missing
        return self.count >= 3 and self.disorder == 0 and self._median > 0 and self.missing <= 0.1 * total

    @property
    def vfr(self) -> bool:
        return self.diffs > 0 and self.odd / self.diffs > self.ODD_SHARE

    @property
    def span(self) -> float:
        """Длительность видеоряда: от первого кадра до конца последнего."""
        return (self.last - self.first) + (self.last_dur if self.last_dur > 0 else self._median)


def _scan_timestamps(ffprobe: str, path: Path, stream_index: int, timeout: float) -> _PtsScan | None:
    """Читает метки времени пакетов потоком. None, если не удалось (ошибка или тайм-аут)."""
    cmd = [ffprobe, "-v", "error", "-select_streams", str(stream_index),
           "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0", str(path)]
    err = tempfile.TemporaryFile()
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
    except OSError:
        err.close()
        return None
    timed_out = threading.Event()

    def kill() -> None:
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(timeout, kill)
    timer.start()
    scan = _PtsScan()
    try:
        for raw in proc.stdout:
            parts = raw.decode("utf-8", errors="replace").strip().split(",")
            try:
                pts = float(parts[0])
            except (ValueError, IndexError):
                scan.missing += 1
                continue
            try:
                dur = float(parts[1])
            except (ValueError, IndexError):
                dur = 0.0
            scan.add(pts, dur)
        code = proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        err.close()
    if timed_out.is_set() or code != 0:
        return None
    scan.finish()
    return scan


@lru_cache(maxsize=4)
def _passthrough_args(ffmpeg: str) -> tuple[str, ...]:
    """Параметры "без дублирования и пропуска кадров": -fps_mode (FFmpeg 5.1+) или -vsync."""
    try:
        res = _run([ffmpeg, "-hide_banner", "-h", "full"], 60)
        if "-fps_mode" not in _text(res.stdout, 10**8):
            return ("-vsync", "passthrough")
    except MediaError:
        pass
    return ("-fps_mode", "passthrough")


@dataclass
class VideoInfo:
    path: Path
    ffmpeg: str
    ffprobe: str
    width: int           # размер кадра после автоповорота
    height: int
    fps: Fraction        # частота кадров результата
    frames: int          # число кадров (для VFR и неопределённых случаев - оценка)
    duration: float      # секунды
    has_audio: bool
    audio_codec: str | None
    vfr: bool            # переменная частота кадров (или не удалось исключить)
    vfr_uncertain: bool  # метки времени прочитать не удалось: выбран безопасный путь как для VFR
    video_start: float   # start_time видеодорожки и звука (с), для сохранения их взаимного сдвига
    audio_start: float


def probe_video(path: Path) -> VideoInfo:
    ffmpeg = _find_tool("ffmpeg", "FFMPEG_PATH")
    ffprobe = _find_tool("ffprobe", "FFPROBE_PATH")
    path = Path(path).resolve()

    res = _run([ffprobe, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)], 60)
    if res.returncode != 0:
        raise MediaError(f"Не удалось прочитать видео: {_text(res.stderr) or 'FFprobe вернул ошибку'}")
    try:
        data = json.loads(res.stdout.decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise MediaError("FFprobe вернул нечитаемый ответ.") from exc

    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise MediaError("В файле нет видеодорожки.")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width, height = int(video["width"]), int(video["height"])
    rotation = 0
    for side in video.get("side_data_list", []) or []:
        if "rotation" in side:
            rotation = int(float(side["rotation"]))
    if not rotation:
        rotation = int(float((video.get("tags") or {}).get("rotate", 0) or 0))
    if abs(rotation) % 180 == 90:          # FFmpeg применяет поворот при декодировании
        width, height = height, width

    r_fps, avg_fps = _frac(video.get("r_frame_rate")), _frac(video.get("avg_frame_rate"))
    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0)

    # Метки времени всех пакетов читаются потоком (память не растёт с длиной видео).
    scan = _scan_timestamps(ffprobe, path, int(video["index"]), SCAN_TIMEOUT)
    uncertain = False
    if scan is not None and scan.reliable:
        frames = scan.count
        vfr = scan.vfr
        if vfr:
            # одна запись на исходный кадр в среднем, длительность - реальная по меткам
            duration = scan.span
            fps = Fraction(frames / duration).limit_denominator(1000)
        else:
            fps = r_fps or avg_fps
            if not fps or abs(1.0 / scan.median - float(fps)) / float(fps) > 0.02:
                fps = Fraction(1.0 / scan.median).limit_denominator(1001)
            duration = frames / float(fps)
    elif scan is not None and 0 < scan.count < 3 and scan.disorder == 0:
        # один-два кадра: нерегулярность не определима, считаем постоянной частотой
        fps = r_fps or avg_fps or Fraction(25)
        frames, vfr = scan.count, False
        duration = frames / float(fps)
    else:
        # Тайм-аут, ошибка или недостоверные метки: молча считать видео CFR нельзя
        # (скорость исказилась бы). Выбирается путь VFR: приведение к постоянной частоте.
        uncertain = vfr = True
        fps = avg_fps or r_fps
        if not fps:
            raise MediaError("Не удалось определить частоту кадров видео.")
        frames = max(1, round(duration * float(fps)))

    return VideoInfo(
        path=path, ffmpeg=ffmpeg, ffprobe=ffprobe, width=width, height=height, fps=fps, frames=frames,
        duration=duration, has_audio=audio is not None,
        audio_codec=(audio or {}).get("codec_name"), vfr=vfr, vfr_uncertain=uncertain,
        video_start=float(video.get("start_time") or 0.0),
        audio_start=float((audio or {}).get("start_time") or 0.0),
    )


def _has_encoder(ffmpeg: str, name: str) -> bool:
    res = _run([ffmpeg, "-hide_banner", "-encoders"], 60)
    return any(line.split()[1:2] == [name] for line in _text(res.stdout, 10**7).splitlines())


class _Decoder:
    """FFmpeg-процесс: декодирует видео в поток сырых RGB-кадров (stdout)."""

    def __init__(self, info: VideoInfo, vf: str | None, limit_seconds: float | None = None) -> None:
        self.w, self.h = info.width, info.height
        cmd = [info.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if limit_seconds is not None:
            cmd += ["-t", f"{limit_seconds:.3f}"]          # читать и декодировать только начало видео
        cmd += ["-i", str(info.path)]
        if vf:
            cmd += ["-vf", vf]
        # rawvideo по умолчанию работает в режиме постоянной частоты: FFmpeg дублирует или
        # пропускает кадры при сдвиге старта и пробелах. passthrough отдаёт кадры как есть.
        cmd += list(_passthrough_args(info.ffmpeg))
        cmd += ["-an", "-sn", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
        self._err = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self._err)
        except OSError as exc:
            self._err.close()
            raise MediaError(f"Не удалось запустить FFmpeg: {exc}") from exc

    def _stderr(self) -> str:
        self._err.seek(0)
        return _text(self._err.read())

    def frames(self) -> Iterator[Image.Image]:
        size = self.w * self.h * 3
        count = 0
        while True:
            buf = bytearray(size)
            view = memoryview(buf)
            got = 0
            while got < size:
                n = self.proc.stdout.readinto(view[got:])
                if not n:
                    break
                got += n
            if got == size:
                count += 1
                yield Image.frombytes("RGB", (self.w, self.h), bytes(buf))
                continue
            code = self.proc.wait()
            if code != 0:
                raise MediaError(f"FFmpeg не смог декодировать видео: {self._stderr() or f'код {code}'}")
            if got and count == 0:
                raise MediaError(f"Размер кадра не совпал с ожидаемым {self.w}x{self.h}.")
            return

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            for stream in (self.proc.stdout, self._err):
                try:
                    stream.close()
                except OSError:
                    pass

    def __enter__(self) -> "_Decoder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _Encoder:
    """FFmpeg-процесс: принимает сырые RGB-кадры (stdin) и пишет MP4 (H.264, yuv420p)."""

    def __init__(self, info: VideoInfo, w: int, h: int, tmp: Path, keep_audio: bool, cfg: EngineConfig) -> None:
        cmd = [info.ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
        audio = keep_audio and info.has_audio
        if audio:
            # FFmpeg отсчитывает время входного файла от самого раннего потока; чтобы звук и
            # видео остались в прежнем взаимном положении, новое видео сдвигается на ту же величину
            offset = info.video_start - min(info.video_start, info.audio_start)
            if offset > 0.001:
                cmd += ["-itsoffset", f"{offset:.6f}"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                "-framerate", f"{info.fps.numerator}/{info.fps.denominator}", "-i", "pipe:0"]
        if audio:
            cmd += ["-i", str(info.path)]
        cmd += ["-map", "0:v:0"]
        if audio:
            cmd += ["-map", "1:a:0"]
        # чётные размеры для yuv420p: недостающая строка/столбец добавляется чёрным
        cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                "-c:v", "libx264", "-preset", cfg.mp4_preset, "-crf", str(cfg.mp4_crf), "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-movflags", "+faststart"] + list(_passthrough_args(info.ffmpeg))
        if audio:
            cmd += ["-c:a", "copy"] if info.audio_codec == "aac" else ["-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-an"]
        cmd += ["-f", "mp4", str(tmp)]
        self._err = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err)
        except OSError as exc:
            self._err.close()
            raise MediaError(f"Не удалось запустить FFmpeg: {exc}") from exc

    def _stderr(self) -> str:
        self._err.seek(0)
        return _text(self._err.read())

    def write(self, data: bytes) -> None:
        try:
            self.proc.stdin.write(data)
        except OSError as exc:      # включая BrokenPipeError
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            raise MediaError(f"FFmpeg прекратил кодирование: {self._stderr() or exc}") from exc

    def finish(self) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        code = self.proc.wait()
        if code != 0:
            raise MediaError(f"FFmpeg не смог записать видео: {self._stderr() or f'код {code}'}")

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            for stream in (self.proc.stdin, self._err):
                try:
                    stream.close()
                except OSError:
                    pass

    def __enter__(self) -> "_Encoder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _first_frame(frames: Iterator[Image.Image]) -> Image.Image:
    first = next(frames, None)
    if first is None:
        raise MediaError("В видео не найдено ни одного кадра.")
    return first


def _check_count(info: VideoInfo, done: int, log: Log) -> None:
    """Предупреждение, если число обработанных кадров заметно отличается от ожидаемого
    (например, повреждённый источник, который FFmpeg дочитал не до конца)."""
    tolerance = 1 if not info.vfr else max(2, round(0.02 * info.frames))
    if abs(done - info.frames) > tolerance:
        log(f"      ВНИМАНИЕ: обработано {done} кадров, ожидалось около {info.frames}. "
            "Исходный файл мог быть повреждён или оборван.")


def _video_to_mp4(info: VideoInfo, cfg: EngineConfig, tmp: Path, keep_audio: bool, log: Log,
                  limit_seconds: float | None = None) -> None:
    # CFR: кадры берутся как есть (passthrough);
    # VFR: приводятся к постоянной частоте, длительность и скорость сохраняются.
    # limit_seconds (режим анимации): только первые limit_seconds секунд, не больше floor(limit * fps) кадров,
    # поэтому длительность результата не превышает лимит.
    vf = f"fps={info.fps.numerator}/{info.fps.denominator}" if info.vfr else None
    cap = decode_limit = None
    if limit_seconds is not None and info.duration > limit_seconds:
        cap = max(1, math.floor(limit_seconds * float(info.fps) + 1e-9))
        decode_limit = limit_seconds + 1.0 / float(info.fps)      # запас в один кадр: нужное число кадров гарантировано
        log(f"      исходник {info.duration:.2f} с, обрабатываются первые {limit_seconds:g} с ({cap} кадров)")
    with _Decoder(info, vf, decode_limit) as dec:
        frames = dec.frames()
        first = _first_frame(frames)
        log("[1/2] Планирование сетки по первому кадру")
        acfg, grid, glyphs, black_thr = plan_animation(first, cfg, cfg.anim_mp4_max_pixels, log)

        log("[2/2] Обработка кадров")
        progress = _Progress(cap or info.frames, log, "кадры")

        def work(img: Image.Image) -> bytes:
            return render_frame(img, grid, glyphs, acfg, black_thr).tobytes()

        source = chain([first], frames)
        if cap is not None:
            source = islice(source, cap)                          # остальное не обрабатывается
        with _Encoder(info, grid.out_w, grid.out_h, tmp, keep_audio, acfg) as enc:
            for data in _ordered_map(work, source, _worker_count(acfg)):
                enc.write(data)
                progress.tick()
            log("      завершение кодирования...")
            enc.finish()
        if cap is None:
            _check_count(info, progress.done, log)


def _video_to_gif(info: VideoInfo, cfg: EngineConfig, tmp: Path, log: Log) -> None:
    # частота GIF кратна 1/100 с (длительность кадра в сотых долях секунды)
    delay = max(2, round(100 / min(float(info.fps), cfg.gif_max_fps)))
    limit_cs = int(round(cfg.gif_max_seconds * 100))
    duration: int | list[int] = delay * 10
    decode_limit = None
    if info.duration * 100 > limit_cs:
        # Источник длиннее лимита: ровно n кадров по delay, а последний получает остаток до границы.
        # Декодеру даётся запас в один кадр GIF (-t чуть больше лимита): иначе FFmpeg может не отдать
        # последний кадр у границы. Лишнее не обрабатывается: берутся только первые n кадров.
        total = math.ceil(limit_cs / delay)
        duration = [delay * 10] * (total - 1) + [(limit_cs - delay * (total - 1)) * 10]
        decode_limit = cfg.gif_max_seconds + delay / 100
        log(f"      исходник {info.duration:.2f} с, обрабатываются первые {cfg.gif_max_seconds:g} с")
    else:
        total = max(1, round(info.duration * 100 / delay))
    log(f"      GIF: {100 / delay:.2f} кадров/с, примерно {total} кадров")
    with _Decoder(info, f"fps=100/{delay}", decode_limit) as dec:
        frames = dec.frames()
        first = _first_frame(frames)
        log("[1/2] Планирование сетки по первому кадру")
        acfg, grid, glyphs, black_thr = plan_animation(first, cfg, _gif_pixel_cap(cfg, total), log)
        log("[2/2] Обработка кадров")
        capped = islice(chain([first], frames), total) if decode_limit is not None else chain([first], frames)
        _write_gif(capped, acfg, grid, glyphs, black_thr, tmp, duration, 0, total, log)


def convert_gif_to_mp4(path: Path, cfg: EngineConfig | None = None, log: Log = print,
                       confirm: Callable[[GifPlan], bool] | None = None) -> Path:
    """GIF -> MP4-анимация: H.264 без звука, "<имя>_ascii_anim.mp4", стандартная детализация,
    длительность не больше cfg.gif_max_seconds.

    MP4 пишется с постоянной частотой: шаг - наибольший общий делитель задержек кадров, каждый кадр
    GIF отрисовывается один раз и передаётся кодировщику столько раз, сколько шагов он длится.
    Поэтому длительности кадров сохраняются точно.

    confirm(plan) - как в convert_gif.
    """
    cfg = config_for_mode(STANDARD, cfg or EngineConfig())
    path = Path(path).resolve()
    t0 = time.perf_counter()
    log("Обнаружен формат: анимированный GIF")
    ffmpeg = _find_tool("ffmpeg", "FFMPEG_PATH")
    if not _has_encoder(ffmpeg, "libx264"):
        raise MediaError("В установленной сборке FFmpeg нет кодировщика libx264 (H.264). "
                         "Установите полную сборку FFmpeg.\n" + FFMPEG_DOWNLOAD_HINT)
    out = tmp = None
    try:
        with Image.open(path) as im:
            n = getattr(im, "n_frames", 1)
            if n < 2:
                raise MediaError("Этот GIF не анимирован.")
            durations = []
            for i in range(n):
                im.seek(i)
                d = int(im.info.get("duration", 0) or 0)
                durations.append(d if d >= GIF_MIN_DELAY_MS else GIF_DEFAULT_DELAY_MS)

            plan = _gif_plan(sum(durations) / 1000, cfg)
            if plan.truncated and confirm is not None and not confirm(plan):
                raise ConversionCancelled("Конвертация отменена.")
            out, tmp = _paths(cfg, path, ".mp4", "_anim")      # файлы создаются только после подтверждения

            durations = _limit_durations(durations, int(round(cfg.gif_max_seconds * 1000)))
            m = len(durations)
            step = math.gcd(*durations)                        # мс на один кадр MP4
            repeats = [d // step for d in durations]
            fps = Fraction(1000, step)
            im.seek(0)
            first = _gif_rgb(im)
            log(f"      кадров: {n}, размер {im.width}x{im.height}, длительность {plan.source_seconds:.2f} с")
            if sum(durations) / 1000 < plan.source_seconds:
                log(f"      обрабатываются первые {sum(durations) / 1000:.2f} с (лимит {cfg.gif_max_seconds:g} с): "
                    f"{m} кадров из {n}")

            log("[1/2] Планирование сетки по первому кадру")
            acfg, grid, glyphs, black_thr = plan_animation(first, cfg, cfg.anim_mp4_max_pixels, log)

            def frames() -> Iterator[tuple[Image.Image, int]]:
                for i in range(m):
                    im.seek(i)                                 # по порядку: Pillow применяет disposal
                    yield _gif_rgb(im), repeats[i]

            def work(item: tuple[Image.Image, int]) -> tuple[bytes, int]:
                return render_frame(item[0], grid, glyphs, acfg, black_thr).tobytes(), item[1]

            log(f"[2/2] Обработка кадров (MP4: {float(fps):.3f} кадров/с)")
            progress = _Progress(m, log, "кадры")
            info = VideoInfo(path=path, ffmpeg=ffmpeg, ffprobe="", width=im.width, height=im.height, fps=fps,
                             frames=sum(repeats), duration=sum(durations) / 1000, has_audio=False,
                             audio_codec=None, vfr=False, vfr_uncertain=False, video_start=0.0, audio_start=0.0)
            with _Encoder(info, grid.out_w, grid.out_h, tmp, False, acfg) as enc:
                for data, count in _ordered_map(work, frames(), _worker_count(acfg)):
                    for _ in range(count):
                        enc.write(data)
                    progress.tick()
                log("      завершение кодирования...")
                enc.finish()
        os.replace(tmp, out)
    except BaseException:
        if tmp is not None:
            _remove(tmp)
        raise
    log(f"Готово за {time.perf_counter() - t0:.1f} с.")
    log(f"Результат: {out}")
    return out


def convert_video(info: VideoInfo, cfg: EngineConfig | None = None, to_gif: bool = False,
                  keep_audio: bool = True, log: Log = print,
                  confirm: Callable[[GifPlan], bool] | None = None, animation: bool = False) -> Path:
    """MP4 -> MP4, GIF или MP4-анимация.

    to_gif=True: настоящий GIF. animation=True (режим GIF-анимации): MP4 H.264 без звука, имя
    "<имя>_ascii_anim.mp4". Оба режима - всегда стандартная детализация и длительность не больше
    cfg.gif_max_seconds; keep_audio в них игнорируется.

    confirm(plan) вызывается до начала обработки и только если видео заметно длиннее лимита;
    False отменяет конвертацию (ConversionCancelled, файлы не создаются).
    """
    cfg = cfg or EngineConfig()
    if animation and to_gif:
        raise ValueError("animation и to_gif нельзя использовать вместе.")
    if to_gif or animation:
        cfg = config_for_mode(STANDARD, cfg)                       # анимация не использует детализированный режим
        plan = _gif_plan(info.duration, cfg)
        if plan.truncated and confirm is not None and not confirm(plan):
            raise ConversionCancelled("Конвертация отменена.")
    t0 = time.perf_counter()
    out, tmp = _paths(cfg, info.path, ".gif" if to_gif else ".mp4", "_anim" if animation else "")
    try:
        if not to_gif and not _has_encoder(info.ffmpeg, "libx264"):
            raise MediaError("В установленной сборке FFmpeg нет кодировщика libx264 (H.264). "
                             "Установите полную сборку FFmpeg.\n" + FFMPEG_DOWNLOAD_HINT)
        if to_gif:
            _video_to_gif(info, cfg, tmp, log)
        elif animation:
            _video_to_mp4(info, cfg, tmp, False, log, cfg.gif_max_seconds)     # без звука
        else:
            _video_to_mp4(info, cfg, tmp, keep_audio, log)
        os.replace(tmp, out)
    except BaseException:
        _remove(tmp)
        raise
    log(f"Готово за {time.perf_counter() - t0:.1f} с.")
    log(f"Результат: {out}")
    return out
