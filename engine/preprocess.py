"""Загрузка фотографии и подготовка рабочего изображения размером с сетку символов."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import GridLayout


def load_image(path: Path) -> Image.Image:
    """Открывает фотографию как RGB с учётом EXIF-ориентации.

    Прозрачность заменяется чёрным фоном. Встроенные цветовые профили не
    учитываются: изображение считается sRGB.
    """
    with Image.open(path) as im:
        im.load()
        img = ImageOps.exif_transpose(im)
        if "A" in img.getbands():
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            img = Image.alpha_composite(bg, rgba)
        return img.convert("RGB")


@dataclass
class Cells:
    small: np.ndarray      # (rows, cols, 3) uint8: один пиксель = одна ячейка (аналог cv2.resize INTER_AREA)
    dark_ref: np.ndarray   # (tile_h*rows, tile_w*cols) uint8: max по каналам sRGB оригинала для проб чёрного


def build_cells(img: Image.Image, grid: GridLayout) -> Cells:
    """Уменьшает фотографию до размера сетки (усреднение по площади, как INTER_AREA).

    Отдельное изображение с несколькими пикселями на ячейку нужно только для
    определения чёрных ячеек: одиночная светлая мелкая деталь не должна пропадать.
    """
    small = np.asarray(img.resize((grid.cols, grid.rows), Image.Resampling.BOX), dtype=np.uint8)
    probe = img.resize(grid.tile_size, Image.Resampling.BILINEAR)
    dark_ref = np.ascontiguousarray(np.asarray(probe, dtype=np.uint8).max(axis=2))
    return Cells(small=np.ascontiguousarray(small), dark_ref=dark_ref)
