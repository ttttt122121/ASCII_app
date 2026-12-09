"""Независимый оптимизированный GIF-кодировщик для ASCII-анимаций.

Не зависит от остального движка (только NumPy и Pillow). Принципы:

* одна общая палитра на весь GIF (быстрее, без мерцания цветов между кадрами);
* индекс 0 - точный чёрный RGB(0, 0, 0), последний индекс палитры - прозрачный;
* кадры записываются как области изменений, где неизменившиеся пиксели - прозрачные
  (disposal "не удалять": прежнее изображение остаётся на месте);
* "изменившийся" пиксель определяется по индексам палитры относительно холста, то есть того,
  что уже показано на экране, а не относительно предыдущего исходного кадра. Допуск
  (tolerance) подавляет мелкие изменения цвета; из-за сравнения с холстом ошибка не копится
  и никогда не превышает допуск плюс ошибку самой палитры;
* переход в чёрный и из чёрного всегда записывается независимо от допуска, поэтому чёрный
  остаётся точным, а тёмные детали не пропадают;
* полностью одинаковые подряд идущие кадры объединяются, длительности суммируются.

Результат детерминирован: одинаковые кадры и параметры дают побайтно одинаковый файл.

Пример::

    palette = GifPalette.build(frames, colors=256)           # frames: список/массив RGB-кадров
    with GifWriter("out.gif", width, height, palette, loop=0, tolerance=8) as gif:
        for frame, duration_cs in ...:
            gif.add(frame, duration_cs)                       # длительность в сотых долях секунды
"""
from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import BinaryIO, Sequence

import numpy as np
from PIL import Image

__all__ = ["GifError", "GifPalette", "GifWriter"]

_LUT_BITS = 6                      # точность таблицы отображения цветов: 6 бит на канал
_MAX_DELAY = 65535                 # длительность кадра в формате GIF - 16 бит (сотые доли секунды)


class GifError(RuntimeError):
    """Ошибка кодирования GIF."""


# ----------------------------------------------------------------------------- палитра


def _pack(rgb: np.ndarray) -> np.ndarray:
    """(…, 3) uint8 -> uint32 вида 0xRRGGBB."""
    r = rgb[..., 0].astype(np.uint32)
    g = rgb[..., 1].astype(np.uint32)
    b = rgb[..., 2].astype(np.uint32)
    return (r << 16) | (g << 8) | b


def _unpack(packed: np.ndarray) -> np.ndarray:
    return np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], axis=-1).astype(np.uint8)


def _make_lut(colors: np.ndarray) -> np.ndarray:
    """Таблица ближайших цветов палитры для ячеек RGB (по _LUT_BITS бит на канал), uint8 (n, n, n).

    Целочисленные значения в float32 точны (меньше 2**24), поэтому результат не зависит от порядка
    суммирования в BLAS: таблица одинакова на любой машине. Равные расстояния - меньший индекс.
    """
    n = 1 << _LUT_BITS
    step = 256 // n
    g = np.arange(n, dtype=np.float32) * step + step // 2              # центры ячеек
    cells = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    pal = colors.astype(np.float32)
    pal_sq = (pal * pal).sum(axis=1)
    out = np.empty(len(cells), dtype=np.uint8)
    for start in range(0, len(cells), 32768):
        chunk = cells[start:start + 32768]
        out[start:start + len(chunk)] = (pal_sq[None, :] - 2.0 * (chunk @ pal.T)).argmin(axis=1)
    return out.reshape(n, n, n)


class GifPalette:
    """Общая палитра GIF.

    colors       - реальные цвета (n, 3) uint8; индекс 0 - всегда точный чёрный.
    transparent  - индекс прозрачного цвета (равен n; в таблице GIF это запись после реальных цветов).
    exact        - True, если все различные цвета выборки поместились в палитру без потерь. Цвета кадров,
                   не попавших в выборку, отображаются на ближайший цвет палитры: ошибка показанного
                   пикселя не превышает допуск плюс эту ошибку палитры.
    """

    def __init__(self, colors: np.ndarray, exact: bool = False) -> None:
        colors = np.ascontiguousarray(colors, dtype=np.uint8).reshape(-1, 3)
        if len(colors) < 1 or len(colors) > 255 or tuple(colors[0]) != (0, 0, 0):
            raise GifError("Палитра: нужно от 1 до 255 цветов, индекс 0 - точный чёрный.")
        self.colors = colors
        self.exact = exact
        self.transparent = len(colors)
        bits = max(1, int(np.ceil(np.log2(len(colors) + 1))))
        self.table_bits = bits                                          # размер таблицы GIF: 2**bits записей
        table = np.zeros((1 << bits, 3), dtype=np.uint8)
        table[:len(colors)] = colors
        self.table = table.tobytes()
        self._lut = _make_lut(colors)
        packed = _pack(colors)
        self._sorter = np.argsort(packed, kind="stable")
        self._sorted_packed = packed[self._sorter]

    # ---- построение

    @classmethod
    def build(cls, frames: Sequence[np.ndarray], colors: int = 256, max_samples: int = 12) -> "GifPalette":
        """Палитра по не более чем max_samples равномерно выбранным кадрам.

        frames  - последовательность RGB-кадров (H, W, 3) uint8 (список, массив или любой объект
                  с len() и индексацией, например кадры, загружаемые с диска по требованию);
        colors  - размер палитры вместе с прозрачным индексом: 256 даёт 255 реальных цветов
                  (чёрный + 254 подобранных).

        Если различных цветов выборки не больше ёмкости, палитра точная для выборки (для кадров вне
        выборки см. GifPalette.exact). Иначе медианное сечение по
        уникальным цветам (чёрный исключён) с весом, равным корню из частоты цвета.
        """
        if not 3 <= colors <= 256:
            raise GifError("Число цветов палитры должно быть от 3 до 256 (с чёрным и прозрачным индексами).")
        count = len(frames)
        if count == 0:
            raise GifError("Для построения палитры нужен хотя бы один кадр.")
        picks = sorted(set(np.linspace(0, count - 1, min(max_samples, count)).round().astype(int).tolist()))

        parts_u, parts_c = [], []
        for i in picks:
            u, c = np.unique(_pack(np.asarray(frames[i], dtype=np.uint8).reshape(-1, 3)), return_counts=True)
            parts_u.append(u)
            parts_c.append(c)
        u_all = np.concatenate(parts_u)
        c_all = np.concatenate(parts_c)
        uniq, inverse = np.unique(u_all, return_inverse=True)
        weight = np.bincount(inverse, weights=c_all)
        keep = uniq != 0                                                # чёрный получает индекс 0 отдельно
        uniq, weight = uniq[keep], weight[keep]

        capacity = colors - 2                                           # без чёрного и прозрачного
        black = np.zeros((1, 3), dtype=np.uint8)
        if len(uniq) <= capacity:
            return cls(np.concatenate([black, _unpack(uniq)]), exact=True)

        reps = np.clip(np.ceil(np.sqrt(weight)), 1, 60).astype(np.int64)
        flat = np.repeat(_unpack(uniq), reps, axis=0)
        side = int(np.ceil(np.sqrt(len(flat))))
        pad = np.repeat(flat[:1], side * side - len(flat), axis=0)
        image = Image.fromarray(np.concatenate([flat, pad]).reshape(side, side, 3))
        quant = image.quantize(colors=capacity, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        palette = np.array(quant.getpalette()[:capacity * 3], dtype=np.uint8).reshape(-1, 3)
        return cls(np.concatenate([black, palette]), exact=False)

    # ---- отображение кадров на палитру

    def map(self, rgb: np.ndarray) -> np.ndarray:
        """RGB-кадр (H, W, 3) uint8 -> индексы палитры (H, W) uint8. Потокобезопасно, детерминированно.

        Пиксели RGB(0, 0, 0) всегда получают индекс 0. Цвета, точно совпадающие с цветом палитры,
        отображаются точно, остальные - на ближайший цвет палитры по таблице _LUT_BITS бит на канал.
        """
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Ожидается кадр RGB формы (H, W, 3) типа uint8.")
        sh = 8 - _LUT_BITS
        idx = self._lut[rgb[..., 0] >> sh, rgb[..., 1] >> sh, rgb[..., 2] >> sh]
        packed = _pack(rgb)
        pos = np.minimum(np.searchsorted(self._sorted_packed, packed), len(self._sorted_packed) - 1)
        hit = self._sorted_packed[pos] == packed
        idx = np.where(hit, self._sorter[pos], idx).astype(np.uint8)
        idx[packed == 0] = 0
        return idx


# ----------------------------------------------------------------------------- кодирование кадров


def _encode_region(region: np.ndarray, table: bytes, transparent: int | None) -> tuple[bytes, int | None]:
    """LZW-данные области (h, w) индексов палитры: (минимальный размер кода + подблоки + терминатор,
    флаг чересстрочности). Кодирует Pillow; из его вывода берутся только данные изображения."""
    h, w = region.shape
    img = Image.frombytes("P", (w, h), region.tobytes())
    img.putpalette(table)
    buf = io.BytesIO()
    # optimize=False обязателен: иначе Pillow (по умолчанию в новых версиях) выбрасывает неиспользуемые
    # записи палитры и ПЕРЕНУМЕРОВЫВАЕТ индексы, а таблицу цветов мы пишем свою.
    kwargs = {"interlace": False, "optimize": False}
    if transparent is not None:
        kwargs["transparency"] = transparent
    img.save(buf, format="GIF", **kwargs)
    data = buf.getvalue()
    if data[:6] not in (b"GIF87a", b"GIF89a"):
        raise GifError("Кодировщик GIF вернул неожиданные данные.")
    pos = 13
    if data[10] & 0x80:
        entries = 2 ** ((data[10] & 7) + 1)
        # защита: если Pillow изменил размер таблицы, индексы могли быть перенумерованы
        # (Pillow округляет таблицу вверх минимум до 4 записей)
        if entries != max(4, len(table) // 3):
            raise GifError("Pillow изменил палитру кадра: индексы могли быть перенумерованы.")
        pos += 3 * entries
    while True:
        block = data[pos]
        if block == 0x21:                                               # расширение (GCE и т.п.): пропускаем
            pos += 2
            while data[pos]:
                pos += data[pos] + 1
            pos += 1
        elif block == 0x2C:                                             # описатель изображения
            flags = data[pos + 9]
            pos += 10
            if flags & 0x80:
                pos += 3 * 2 ** ((flags & 7) + 1)
            start = pos
            pos += 1                                                    # минимальный размер кода LZW
            while data[pos]:
                pos += data[pos] + 1
            pos += 1
            return data[start:pos], flags & 0x40
        else:
            raise GifError("Неожиданная структура GIF от кодировщика.")


class GifWriter:
    """Потоковая запись GIF. Память: палитра, холст и текущий кадр; от числа кадров не зависит.

    path        - путь к файлу или открытый бинарный файловый объект (его закрывает вызывающий код);
    width/height- размер кадров (не больше 65535);
    palette     - общая палитра (GifPalette);
    loop        - None: без повторов (один проход); 0: бесконечно; N: число повторов;
    tolerance   - допуск изменений: пиксель не перезаписывается, пока цвет нового индекса отличается
                  от показанного не более чем на tolerance по любому каналу (0 - без допуска).
                  Переходы в чёрный и из чёрного допуском не подавляются.

    Использование как контекстный менеджер: при выходе без исключения вызывается finish(),
    при исключении - abort() (файл остаётся незавершённым; удалить его должен вызывающий код).
    """

    def __init__(self, path: str | Path | BinaryIO, width: int, height: int, palette: GifPalette,
                 loop: int | None = 0, tolerance: int = 0) -> None:
        if not (1 <= width <= 65535 and 1 <= height <= 65535):
            raise GifError("Размер кадра GIF должен быть от 1 до 65535 пикселей по каждой стороне.")
        if tolerance < 0:
            raise ValueError("tolerance не может быть отрицательным.")
        if loop is not None and not 0 <= loop <= 65535:
            raise ValueError("loop должен быть None или числом от 0 до 65535.")
        self.width, self.height = width, height
        self.palette = palette
        self.tolerance = int(tolerance)
        self.frames_in = 0                  # кадров передано
        self.frames_out = 0                 # кадров записано (после объединения одинаковых)
        self.first_frame_bytes = 0          # размер первого (полного) кадра, байт
        self._bytes = 0                     # размер записанного и ожидающего записи
        self._canvas: np.ndarray | None = None       # индексы того, что сейчас показано на экране
        self._pending: list | None = None            # [left, top, w, h, lzw, interlace, transparent|None, delay]
        self._closed = False

        colors = palette.colors.astype(np.int16)
        # D[i, j] - максимальная разница каналов между цветами палитры i и j (для допуска)
        self._dist = np.abs(colors[:, None, :] - colors[None, :, :]).max(axis=2).astype(np.uint8)

        self._owns = not hasattr(path, "write")
        self._fh: BinaryIO = open(path, "wb") if self._owns else path       # type: ignore[assignment]
        head = (b"GIF89a"
                + struct.pack("<HHBBB", width, height,
                              0x80 | ((palette.table_bits - 1) << 4) | (palette.table_bits - 1), 0, 0)
                + palette.table)
        if loop is not None:
            head += b"\x21\xff\x0bNETSCAPE2.0\x03\x01" + struct.pack("<H", loop) + b"\x00"
        self._write(head)

    # ---- служебное

    def _write(self, data: bytes) -> None:
        self._fh.write(data)
        self._bytes += len(data)

    @property
    def size_estimate(self) -> int:
        """Размер файла, байт, если сейчас вызвать finish() (учитывает ожидающий кадр и завершающий байт)."""
        pending = 0
        if self._pending is not None:
            pending = len(self._pending[4]) + 8 + 10
        return self._bytes + pending + 1

    def _flush(self) -> None:
        if self._pending is None:
            return
        left, top, w, h, lzw, interlace, transparent, delay = self._pending
        packed = 0x04 | (1 if transparent is not None else 0)            # disposal 1: не удалять
        self._write(b"\x21\xf9\x04" + bytes([packed]) + struct.pack("<H", delay)
                    + bytes([transparent or 0, 0]))
        self._write(b"\x2c" + struct.pack("<HHHH", left, top, w, h) + bytes([interlace]))   # без локальной палитры
        self._write(lzw)
        self.frames_out += 1
        self._pending = None

    # ---- добавление кадров

    def add(self, rgb: np.ndarray, duration_cs: int) -> None:
        """Добавляет RGB-кадр (H, W, 3) uint8. Длительность - в сотых долях секунды."""
        if rgb.shape[:2] != (self.height, self.width):
            raise ValueError(f"Размер кадра {rgb.shape[1]}x{rgb.shape[0]} не совпадает с {self.width}x{self.height}.")
        self.add_indexed(self.palette.map(rgb), duration_cs)

    def add_indexed(self, idx: np.ndarray, duration_cs: int) -> None:
        """Добавляет кадр, уже отображённый на палитру (GifPalette.map). Так отображение можно выполнять
        в параллельных потоках, а запись - последовательно."""
        if self._closed:
            raise GifError("Запись уже завершена.")
        if idx.shape != (self.height, self.width) or idx.dtype != np.uint8:
            raise ValueError("Ожидается массив индексов формы (H, W) типа uint8.")
        delay = max(0, min(int(duration_cs), _MAX_DELAY))
        self.frames_in += 1
        trans = self.palette.transparent

        if self._canvas is None:                                         # первый кадр: целиком, без прозрачности
            self._canvas = idx.copy()
            lzw, interlace = _encode_region(idx, self.palette.table, None)
            self._pending = [0, 0, self.width, self.height, lzw, interlace, None, delay]
            self.first_frame_bytes = len(lzw) + 18
            return

        canvas = self._canvas
        changed = self._dist[idx, canvas] > self.tolerance
        # переходы в чёрный и из чёрного допуском не подавляются: чёрный остаётся точным
        changed |= (idx != canvas) & ((idx == 0) | (canvas == 0))

        if not changed.any():
            if self._pending[7] + delay <= _MAX_DELAY:
                self._pending[7] += delay                                # такой же кадр: продлеваем предыдущий
                return
            # слишком долгий кадр: отдельная запись из одного прозрачного пикселя (изображение не меняется)
            self._flush_and_set(0, 0, 1, 1, np.full((1, 1), trans, dtype=np.uint8), trans, delay)
            return

        ys = np.flatnonzero(changed.any(axis=1))
        xs = np.flatnonzero(changed.any(axis=0))
        y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
        mask = changed[y0:y1, x0:x1]
        region = idx[y0:y1, x0:x1].copy()
        region[~mask] = trans                                            # неизменившиеся пиксели - прозрачные
        canvas[y0:y1, x0:x1][mask] = idx[y0:y1, x0:x1][mask]             # холст = то, что теперь показано
        self._flush_and_set(x0, y0, x1 - x0, y1 - y0, region, trans if (~mask).any() else None, delay)

    def _flush_and_set(self, left: int, top: int, w: int, h: int, region: np.ndarray,
                       transparent: int | None, delay: int) -> None:
        lzw, interlace = _encode_region(region, self.palette.table, transparent)
        self._flush()
        self._pending = [left, top, w, h, lzw, interlace, transparent, delay]

    # ---- завершение

    def finish(self) -> None:
        """Дописывает последний кадр и завершает файл."""
        if self._closed:
            return
        if self.frames_in == 0:
            self.abort()
            raise GifError("В GIF не добавлено ни одного кадра.")
        self._flush()
        self._write(b"\x3b")
        self._closed = True
        if self._owns:
            self._fh.close()
        else:
            self._fh.flush()

    def abort(self) -> None:
        """Прекращает запись без завершения файла (файл остаётся неполным)."""
        self._closed = True
        if self._owns and not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "GifWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.abort()
