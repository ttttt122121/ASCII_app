"""Цветовая обработка ячеек (по frame_to_cells из app.py) и чёрные области."""
from __future__ import annotations

import numpy as np

from .config import EngineConfig, GridLayout


def adjust_cells(small: np.ndarray, cfg: EngineConfig) -> np.ndarray:
    """Контраст/яркость, насыщенность, подъём светлых нейтральных областей.

    small: (rows, cols, 3) uint8 RGB. Возвращает uint8 RGB той же формы.
    Порядок и формулы повторяют референс; OpenCV заменён NumPy.
    """
    # 1. cv2.convertScaleAbs(alpha=CONTRAST, beta=BRIGHTNESS)
    x = np.clip(np.rint(np.abs(small.astype(np.float32) * cfg.contrast + cfg.brightness)), 0, 255)

    # 2. Насыщенность: в HSV умножение S на k при неизменных H и V равно
    #    RGB' = V - k * (V - RGB), где V = max(R, G, B); значения ниже 0 отсекаются (S <= 255)
    v = x.max(axis=2, keepdims=True)
    x = np.clip(np.rint(v - cfg.saturation * (v - x)), 0, 255)

    # 3. Подъём светлых нейтральных областей (WHITE_LIFT)
    cmin = x.min(axis=2)
    cmax = x.max(axis=2)
    neutral = 1.0 - (cmax - cmin) / 255.0
    white_mask = np.clip((cmin - 128.0) / 127.0, 0.0, 1.0) ** 2
    white_mask *= neutral
    x = np.clip(x + (255.0 - x) * white_mask[:, :, None] * cfg.white_lift, 0, 255)
    return x.astype(np.uint8)


def quantize_colors(small: np.ndarray, levels_count: int) -> np.ndarray:
    """Квантование цвета до levels_count уровней на канал (формула референса)."""
    levels = levels_count - 1
    return (small.astype(np.uint16) * levels // 255 * 255 // levels).astype(np.uint8)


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
