"""Отрисовка PNG из сетки символов и их цветов."""
from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image

from .color import linear_to_srgb
from .config import GridLayout
from .glyphs import GlyphSet


def render_image(
    idx: np.ndarray,
    colors_lin: np.ndarray,
    glyphs: GlyphSet,
    grid: GridLayout,
    progress: Callable[[float], None] | None = None,
) -> Image.Image:
    """Собирает изображение полосами по строкам символов.

    Глиф окрашивается цветом ячейки и смешивается с чёрным фоном в линейном свете,
    затем переводится в sRGB: так издали средняя яркость совпадает с расчётной.
    Пробелы и чёрные ячейки остаются (0, 0, 0).
    """
    cw, ch = grid.cell_w, grid.cell_h
    out = np.zeros((grid.out_h, grid.out_w, 3), dtype=np.uint8)
    step = max(1, 4_000_000 // (ch * grid.out_w))

    for r0 in range(0, grid.rows, step):
        r1 = min(grid.rows, r0 + step)
        n = r1 - r0
        masks = glyphs.render_masks[idx[r0:r1]]                      # (n, cols, ch, cw)
        strip = masks[..., None] * colors_lin[r0:r1, :, None, None, :]
        strip = strip.transpose(0, 2, 1, 3, 4).reshape(n * ch, grid.cols * cw, 3)
        out[r0 * ch : r1 * ch] = np.rint(linear_to_srgb(strip) * 255.0).astype(np.uint8)
        if progress:
            progress(r1 / grid.rows)

    return Image.fromarray(out, "RGB")
