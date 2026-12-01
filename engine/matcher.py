"""Подбор символов по форме."""
from __future__ import annotations

import numpy as np

from .color import LUMA
from .config import EngineConfig, GridLayout
from .glyphs import GlyphSet


def match_glyphs(
    lin: np.ndarray,
    black: np.ndarray,
    glyphs: GlyphSet,
    grid: GridLayout,
    cfg: EngineConfig,
) -> np.ndarray:
    """Для каждой ячейки выбирает символ (индекс 0..94 в glyphs.chars), int16 (rows, cols).

    Модель: ячейка выглядит как F * g, где g - маска глифа, F - яркость символа
    (в линейном свете). Для каждого глифа F находится по методу наименьших квадратов
    и ограничивается диапазоном [min_symbol_brightness, 1]; выбирается глиф с
    минимальной ошибкой ||T - F*g||^2, где T - яркость тайла фотографии. Так на
    выбор влияет форма: направление штрихов, распределение массы внутри ячейки.

    Чёрные ячейки получают пробел. Остальные пробел не получают: тёмная деталь
    всегда остаётся видимым символом.
    """
    cand = np.arange(1, len(glyphs.chars))
    g = glyphs.match_masks[cand]                # (K, D)
    gg = (g * g).sum(axis=1)                    # (K,)
    gt = np.ascontiguousarray(g.T)
    fmin = cfg.min_symbol_brightness
    d = grid.tile_area

    idx = np.zeros((grid.rows, grid.cols), dtype=np.int16)
    step = max(1, 20_000 // grid.cols)
    for r0 in range(0, grid.rows, step):
        r1 = min(grid.rows, r0 + step)
        todo = ~black[r0:r1].reshape(-1)
        if not todo.any():
            continue
        cells = grid.cells(lin[r0 * grid.tile_h : r1 * grid.tile_h])
        y = (cells.astype(np.float64) @ LUMA).reshape((r1 - r0) * grid.cols, d)[todo]

        a = y @ gt                                          # (n, K): <T, g>
        f = np.clip(a / gg, fmin, 1.0)
        err = np.round(f * (f * gg - 2.0 * a), 9)           # ||T - F g||^2 без константы ||T||^2
        best = cand[np.argmin(err, axis=1)]                 # равные ошибки -> меньший индекс

        block = np.zeros((r1 - r0) * grid.cols, dtype=np.int16)
        block[todo] = best
        idx[r0:r1] = block.reshape(r1 - r0, grid.cols)

    idx[black] = 0
    return idx
