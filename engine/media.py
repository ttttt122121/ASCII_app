"""Анимированные GIF и видео MP4: каждый кадр проходит через обычный ASCII Engine.

Сетка символов, размер шрифта и размер кадра определяются один раз по первому кадру
и дальше не меняются. Кадры обрабатываются независимо друг от друга и по одному
(с небольшим ограниченным конвейером), поэтому видео целиком в память не загружается.
FFmpeg и FFprobe запускаются как отдельные программы через subprocess без shell.
"""
from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from pathlib import Path
from typing import Callable, Iterable, Iterator

from PIL import Image

from .config import EngineConfig
from .pipeline import plan_animation, render_frame

Log = Callable[[str], None]

FFMPEG_DOWNLOAD_HINT = (
    "Где взять: https://ffmpeg.org/download.html (для Windows - сборки gyan.dev или BtbN, "
    "полная сборка 'full' или 'essentials').\n"
    "После установки добавьте папку bin (где лежат ffmpeg.exe и ffprobe.exe) в переменную PATH "
    "и откройте терминал заново. Либо задайте путь к программе переменной окружения "
    "FFMPEG_PATH / FFPROBE_PATH (путь к .exe или к папке bin)."
)


class MediaError(RuntimeError):
    """Ошибка обработки GIF/видео (понятное пользователю сообщение)."""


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


def _paths(cfg: EngineConfig, src: Path, ext: str) -> tuple[Path, Path]:
    """(итоговый путь, временный путь рядом с ним). Итоговый файл появляется только при успехе."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    return cfg.output_dir / f"{src.stem}_ascii{ext}", cfg.output_dir / f".{src.stem}_ascii.partial{ext}"


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _quantize(img: Image.Image) -> Image.Image:
    """Адаптивная палитра на 256 цветов для кадра GIF, без дизеринга (текст остаётся чистым)."""
    return img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def _gif_pixel_cap(cfg: EngineConfig, frames: int) -> int:
    """Лимит пикселей кадра GIF: Pillow держит все кадры в памяти до записи файла."""
    by_memory = cfg.anim_gif_memory_budget // max(1, frames)
    return int(max(cfg.anim_gif_min_pixels, min(cfg.anim_gif_max_pixels, by_memory)))


def _grid_line(grid) -> str:
    return (f"      сетка {grid.cols}x{grid.rows} символов, ячейка {grid.cell_w}x{grid.cell_h} px, "
            f"кадр {grid.out_w}x{grid.out_h}")


def _write_gif(
    frames: Iterable[Image.Image],
    cfg: EngineConfig,
    grid,
    glyphs,
    tmp: Path,
    duration,
    loop: int | None,
    total: int | None,
    log: Log,
) -> None:
    """Обрабатывает кадры (в потоках, по порядку) и пишет GIF во временный файл."""
    progress = _Progress(total, log, "кадры")

    def work(img: Image.Image) -> Image.Image:
        return _quantize(render_frame(img, grid, glyphs, cfg))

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


def convert_gif(path: Path, cfg: EngineConfig | None = None, log: Log = print) -> Path:
    cfg = cfg or EngineConfig()
    path = Path(path)
    t0 = time.perf_counter()
    out, tmp = _paths(cfg, path, ".gif")
    log("Обнаружен формат: анимированный GIF")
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
            im.seek(0)
            first = _gif_rgb(im)
            log(f"      кадров: {n}, размер {im.width}x{im.height}, "
                f"длительность {sum(durations) / 1000:.2f} с")

            log("[1/2] Планирование сетки по первому кадру")
            acfg, grid, glyphs = plan_animation(first, cfg, _gif_pixel_cap(cfg, n))
            log(_grid_line(grid))

            def frames() -> Iterator[Image.Image]:
                yield first
                for i in range(1, n):
                    im.seek(i)
                    yield _gif_rgb(im)

            log("[2/2] Обработка кадров")
            _write_gif(frames(), acfg, grid, glyphs, tmp, durations, loop, n, log)
        os.replace(tmp, out)
    except BaseException:
        _remove(tmp)
        raise
    log(f"Готово за {time.perf_counter() - t0:.1f} с.")
    log(f"Результат: {out}")
    return out


# ----------------------------------------------------------------------------- FFmpeg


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


@dataclass
class VideoInfo:
    path: Path
    ffmpeg: str
    ffprobe: str
    width: int           # размер кадра после автоповорота
    height: int
    fps: Fraction        # частота кадров результата
    frames: int          # число кадров (для VFR - оценка)
    duration: float      # секунды
    has_audio: bool
    audio_codec: str | None
    vfr: bool            # переменная частота кадров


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

    # метки времени пакетов: по ним отличаем постоянную частоту от переменной (VFR)
    pts: list[float] = []
    res = None
    try:
        res = _run([ffprobe, "-v", "error", "-select_streams", str(video["index"]),
                    "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)], 900)
    except MediaError:
        pass
    if res is not None and res.returncode == 0:
        for line in res.stdout.decode("utf-8", errors="replace").splitlines():
            try:
                pts.append(float(line.strip().rstrip(",")))
            except ValueError:
                continue
        pts.sort()

    base = r_fps or avg_fps
    if len(pts) >= 3:
        diffs = [b - a for a, b in zip(pts, pts[1:])]
        med = statistics.median(diffs)
        if med > 0:
            odd = sum(1 for d in diffs if abs(d - med) > 0.25 * med)
            vfr = odd / len(diffs) > 0.01
            if not vfr and (not base or abs(1.0 / med - float(base)) / float(base) > 0.02):
                base = Fraction(1.0 / med).limit_denominator(1001)
        else:
            vfr = False
    else:
        vfr = bool(r_fps and avg_fps and abs(float(r_fps) - float(avg_fps)) / float(r_fps) > 0.005)

    fps = (avg_fps or base) if vfr else base
    if not fps:
        raise MediaError("Не удалось определить частоту кадров видео.")
    if vfr:
        frames = max(1, round(duration * float(fps)))
    else:
        frames = len(pts) or int(video.get("nb_frames") or 0) or max(1, round(duration * float(fps)))
        duration = frames / float(fps)

    return VideoInfo(
        path=path, ffmpeg=ffmpeg, ffprobe=ffprobe, width=width, height=height, fps=fps, frames=frames,
        duration=duration, has_audio=audio is not None,
        audio_codec=(audio or {}).get("codec_name"), vfr=vfr,
    )


def _has_encoder(ffmpeg: str, name: str) -> bool:
    res = _run([ffmpeg, "-hide_banner", "-encoders"], 60)
    return any(line.split()[1:2] == [name] for line in _text(res.stdout, 10**7).splitlines())


class _Decoder:
    """FFmpeg-процесс: декодирует видео в поток сырых RGB-кадров (stdout)."""

    def __init__(self, info: VideoInfo, vf: str | None) -> None:
        self.w, self.h = info.width, info.height
        cmd = [info.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(info.path)]
        if vf:
            cmd += ["-vf", vf]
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
        cmd = [info.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-framerate", f"{info.fps.numerator}/{info.fps.denominator}", "-i", "pipe:0"]
        audio = keep_audio and info.has_audio
        if audio:
            cmd += ["-i", str(info.path)]
        cmd += ["-map", "0:v:0"]
        if audio:
            cmd += ["-map", "1:a:0"]
        # чётные размеры для yuv420p: недостающая строка/столбец добавляется чёрным
        cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                "-c:v", "libx264", "-preset", cfg.mp4_preset, "-crf", str(cfg.mp4_crf), "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-movflags", "+faststart"]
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


def _video_to_mp4(info: VideoInfo, cfg: EngineConfig, tmp: Path, keep_audio: bool, log: Log) -> None:
    # CFR: кадры берутся как есть (rawvideo не дублирует и не отбрасывает кадры);
    # VFR: приводятся к постоянной средней частоте, длительность и скорость сохраняются
    vf = f"fps={info.fps.numerator}/{info.fps.denominator}" if info.vfr else None
    with _Decoder(info, vf) as dec:
        frames = dec.frames()
        first = _first_frame(frames)
        log("[1/2] Планирование сетки по первому кадру")
        acfg, grid, glyphs = plan_animation(first, cfg, cfg.anim_mp4_max_pixels)
        log(_grid_line(grid))

        log("[2/2] Обработка кадров")
        progress = _Progress(info.frames, log, "кадры")

        def work(img: Image.Image) -> bytes:
            return render_frame(img, grid, glyphs, acfg).tobytes()

        with _Encoder(info, grid.out_w, grid.out_h, tmp, keep_audio, acfg) as enc:
            for data in _ordered_map(work, chain([first], frames), _worker_count(acfg)):
                enc.write(data)
                progress.tick()
            log("      завершение кодирования...")
            enc.finish()


def _video_to_gif(info: VideoInfo, cfg: EngineConfig, tmp: Path, log: Log) -> None:
    # частота GIF кратна 1/100 с (длительность кадра в сотых долях секунды)
    delay = max(2, round(100 / min(float(info.fps), cfg.gif_max_fps)))
    total = max(1, round(info.duration * 100 / delay))
    log(f"      GIF: {100 / delay:.2f} кадров/с, примерно {total} кадров")
    with _Decoder(info, f"fps=100/{delay}") as dec:
        frames = dec.frames()
        first = _first_frame(frames)
        log("[1/2] Планирование сетки по первому кадру")
        acfg, grid, glyphs = plan_animation(first, cfg, _gif_pixel_cap(cfg, total))
        log(_grid_line(grid))
        log("[2/2] Обработка кадров")
        _write_gif(chain([first], frames), acfg, grid, glyphs, tmp, delay * 10, 0, total, log)


def convert_video(info: VideoInfo, cfg: EngineConfig | None = None, to_gif: bool = False,
                  keep_audio: bool = True, log: Log = print) -> Path:
    cfg = cfg or EngineConfig()
    t0 = time.perf_counter()
    out, tmp = _paths(cfg, info.path, ".gif" if to_gif else ".mp4")
    try:
        if not to_gif and not _has_encoder(info.ffmpeg, "libx264"):
            raise MediaError("В установленной сборке FFmpeg нет кодировщика libx264 (H.264). "
                             "Установите полную сборку FFmpeg.\n" + FFMPEG_DOWNLOAD_HINT)
        if to_gif:
            _video_to_gif(info, cfg, tmp, log)
        else:
            _video_to_mp4(info, cfg, tmp, keep_audio, log)
        os.replace(tmp, out)
    except BaseException:
        _remove(tmp)
        raise
    log(f"Готово за {time.perf_counter() - t0:.1f} с.")
    log(f"Результат: {out}")
    return out
