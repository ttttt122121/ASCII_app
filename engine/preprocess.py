"""Загрузка фотографии и подготовка рабочего изображения (тайлов) для подбора символов."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .analysis import ImageStats
from .color import LUMA, linear_to_srgb, srgb_to_linear
from .config import EngineConfig, GridLayout

_LUMA32 = LUMA.astype(np.float32)


def load_image(path: Path) -> Image.Image:
    """Открывает фотографию как RGB с учётом EXIF-ориентации.

    Прозрачность заменяется чёрным фоном. Встроенные цветовые профили не
    учитываются: изображение считается sRGB.
    """
    img = Image.open(path)
    img.load()
    img = ImageOps.exif_transpose(img)
    if "A" in img.getbands():
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        img = Image.alpha_composite(bg, rgba)
    return img.convert("RGB")


def gaussian_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Разделимое гауссово размытие 2D-массива float32 (края - повтор границы)."""
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= k.sum()
    out = np.asarray(a, dtype=np.float32)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        p = np.pad(out, pad, mode="edge")
        n = out.shape[axis]
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + n)
            acc += w * p[tuple(sl)]
        out = acc
    return out


@dataclass
class Tiles:
    lin: np.ndarray        # (tile_h*rows, tile_w*cols, 3) float32, линейный RGB, после улучшений
    dark_ref: np.ndarray   # (tile_h*rows, tile_w*cols) uint8, max по каналам sRGB оригинала, без улучшений


def build_tiles(img: Image.Image, grid: GridLayout, stats: ImageStats, cfg: EngineConfig) -> Tiles:
    tw, th = grid.tile_size

    src = img
    if src.width * src.height > cfg.max_source_pixels:
        factor = math.ceil(math.sqrt(src.width * src.height / cfg.max_source_pixels))
        src = src.reduce(factor)

    # уменьшение в линейном свете: усреднение в sRGB искажает яркость мелких деталей
    arr = np.asarray(src, dtype=np.uint8)
    lut = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0)
    lin = np.empty((th, tw, 3), dtype=np.float32)
    for c in range(3):
        chan = Image.fromarray(np.ascontiguousarray(lut[arr[..., c]]))
        res = chan.resize((tw, th), Image.Resampling.LANCZOS)
        lin[..., c] = np.clip(np.asarray(res, dtype=np.float32), 0.0, 1.0)
    del arr

    dark_ref = np.asarray(src.resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8).max(axis=2)
    dark_ref = np.ascontiguousarray(dark_ref)

    return Tiles(lin=_enhance(lin, grid, stats, cfg), dark_ref=dark_ref)


def _enhance(lin: np.ndarray, grid: GridLayout, stats: ImageStats, cfg: EngineConfig) -> np.ndarray:
    """Аккуратное улучшение: подъём светов, локальный контраст, резкость.

    Всё работает через изменение яркости (одинаковая добавка ко всем каналам в sRGB),
    поэтому оттенки сохраняются. Тёмные участки не поднимаются: нижняя граница
    уровней не трогается, чёрный остаётся чёрным.
    """
    tw, th = grid.tile_size
    rgb = linear_to_srgb(lin)
    del lin
    if stats.highlight_gain > 1.0:
        rgb *= stats.highlight_gain
        np.clip(rgb, 0.0, 1.0, out=rgb)

    y = rgb @ _LUMA32

    cell_mean = y.reshape(grid.rows, grid.tile_h, grid.cols, grid.tile_w).mean(axis=(1, 3))
    local = gaussian_blur(cell_mean, cfg.local_contrast_sigma_cells)
    local_full = np.asarray(
        Image.fromarray(local.astype(np.float32)).resize((tw, th), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    delta = stats.local_contrast * (y - local_full)
    del local_full
    delta += stats.sharpen * (y - gaussian_blur(y, cfg.sharpen_sigma_px))

    rgb += delta[..., None]
    np.clip(rgb, 0.0, 1.0, out=rgb)
    return srgb_to_linear(rgb)
