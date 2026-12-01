"""Цвет: sRGB <-> линейный свет, чёрные области, цвета символов."""
from __future__ import annotations

import numpy as np

from .config import EngineConfig, GridLayout
from .glyphs import GlyphSet

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def tone_map(lin: np.ndarray, exponent: float, scale: float) -> None:
    """Целевая яркость ячеек (на месте): яркость L -> scale * L**exponent, оттенок сохраняется.

    scale - максимум яркости, достижимый ячейкой (плотность самого плотного глифа).
    exponent < 1 поднимает средние тона и тёмные детали: при физически точном
    масштабировании (exponent = 1) изображение выглядит заметно темнее оригинала.
    Чёрный (0) остаётся нулём.
    """
    y = lin @ LUMA.astype(np.float32)
    gain = np.zeros_like(y)
    pos = y > 1e-6
    gain[pos] = y[pos] ** (exponent - 1.0)
    lin *= gain[..., None]
    peak = np.maximum(lin.max(axis=2), 1.0)       # насыщенные цвета не должны вылезать за 1
    lin /= peak[..., None]
    lin *= np.float32(scale)


def black_cells(dark_ref: np.ndarray, grid: GridLayout, threshold: float, cfg: EngineConfig) -> np.ndarray:
    """Маска ячеек, которые считаются чёрными (bool, rows x cols).

    dark_ref - uint8 (tile_h*rows, tile_w*cols): максимум по каналам sRGB исходной
    фотографии (до любых улучшений). Ячейка чёрная, если даже яркие 3% её пикселей
    не превышают порог: одиночная светлая мелкая деталь ячейку не обнуляет.
    """
    d = grid.tile_area
    k = min(d - 1, int(round(cfg.black_percentile / 100.0 * (d - 1))))
    out = np.zeros((grid.rows, grid.cols), dtype=bool)
    step = max(1, 4_000_000 // (grid.cols * d))
    for r0 in range(0, grid.rows, step):
        r1 = min(grid.rows, r0 + step)
        cells = grid.cells(dark_ref[r0 * grid.tile_h : r1 * grid.tile_h])
        flat = cells.reshape(r1 - r0, grid.cols, d)
        out[r0:r1] = np.partition(flat, k, axis=-1)[..., k] <= threshold
    return out


def cell_colors(
    lin: np.ndarray,
    idx: np.ndarray,
    black: np.ndarray,
    glyphs: GlyphSet,
    grid: GridLayout,
    cfg: EngineConfig,
    saturation_gain: float,
) -> np.ndarray:
    """Линейный RGB цвет каждого символа, float32 (rows, cols, 3).

    Цвет - решение метода наименьших квадратов по каждому каналу для выбранного
    глифа: символ покрывает только часть ячейки, поэтому его цвет ярче среднего
    цвета тайла. Чёрные ячейки получают (0, 0, 0).
    """
    d = grid.tile_area
    out = np.zeros((grid.rows, grid.cols, 3), dtype=np.float32)
    fmin = cfg.min_symbol_brightness
    step = max(1, 2_000_000 // (grid.cols * d))
    for r0 in range(0, grid.rows, step):
        r1 = min(grid.rows, r0 + step)
        cells = grid.cells(lin[r0 * grid.tile_h : r1 * grid.tile_h])
        t = cells.reshape((r1 - r0) * grid.cols, d, 3).astype(np.float64)
        g = glyphs.match_masks[idx[r0:r1].reshape(-1)]
        gg = np.maximum((g * g).sum(axis=1), 1e-12)
        c = np.einsum("nd,ndc->nc", g, t) / gg[:, None]
        c = np.clip(c, 0.0, 1.0)

        # символ не должен быть темнее нижней границы яркости: иначе мелкие
        # тёмные детали станут нечитаемыми; общий тон держит плотность глифа
        y = c @ LUMA
        dark = y < fmin
        scale = np.where(y > 1e-9, fmin / np.maximum(y, 1e-9), 1.0)
        c = np.where(dark[:, None], c * scale[:, None], c)
        c[dark & (y <= 1e-9)] = fmin
        c = c / np.maximum(c.max(axis=1, keepdims=True), 1.0)

        if abs(saturation_gain - 1.0) > 1e-3:
            s = linear_to_srgb(c).astype(np.float64)
            ys = s @ LUMA
            s = np.clip(ys[:, None] + saturation_gain * (s - ys[:, None]), 0.0, 1.0)
            c = srgb_to_linear(s).astype(np.float64)

        out[r0:r1] = c.reshape(r1 - r0, grid.cols, 3).astype(np.float32)

    out[black] = 0.0
    return out
