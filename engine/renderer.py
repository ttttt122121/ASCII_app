"""Отрисовка PNG: слой символов (как в референсе) и отдельное свечение."""
from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image, ImageFilter

from .config import EngineConfig, GridLayout
from .glyphs import GlyphSet


def _glow_layer(low: np.ndarray, cfg: EngineConfig, px_per_cell_w: int) -> np.ndarray:
    """Свечение из уменьшенной копии слоя символов.

    Сумма двух гауссовых размытий (тесный ореол + мягкое затухание) минус широкое
    размытие: в однородных плотных областях разность близка к нулю, поэтому нет
    сплошной цветной дымки, а ореол остаётся у границ и ярких деталей. Работает на
    уменьшенном слое (несколько пикселей на ячейку), без полноразмерных копий.
    """
    img = Image.fromarray(low)
    glow = np.zeros(low.shape, dtype=np.float32)
    for sigma, weight in zip(cfg.glow_sigmas_cells, cfg.glow_weights):
        blurred = img.filter(ImageFilter.GaussianBlur(sigma * px_per_cell_w))
        glow += weight * np.asarray(blurred, dtype=np.float32)
    wide = img.filter(ImageFilter.GaussianBlur(cfg.glow_wide_sigma_cells * px_per_cell_w))
    glow -= cfg.glow_wide_weight * np.asarray(wide, dtype=np.float32)
    return np.clip(np.rint(glow * cfg.glow_strength), 0, 255).astype(np.uint8)


def render_image(
    idx: np.ndarray,
    colors: np.ndarray,
    black: np.ndarray,
    glyphs: GlyphSet,
    grid: GridLayout,
    cfg: EngineConfig,
    progress: Callable[[float], None] | None = None,
) -> Image.Image:
    """Собирает изображение полосами по строкам символов.

    Проход 1: слой символов. Пиксель = цвет ячейки * альфа глифа / 255 на чёрном
    фоне (как в референсе); параллельно копится уменьшенная копия слоя.
    Проход 2: из уменьшенной копии строится свечение; оно ограничивается ячейками,
    которые не чёрные, и добавляется под чёткий слой режимом screen
    (255 - (255 - a)(255 - b)/255): яркие пиксели самих символов не меняются.
    """
    cw, ch = grid.cell_w, grid.cell_h
    glow_on = cfg.glow_strength > 0
    gw = max(1, cfg.glow_px_w)
    gh = max(1, round(gw * ch / cw))

    out = np.zeros((grid.out_h, grid.out_w, 3), dtype=np.uint8)
    low = np.zeros((grid.rows * gh, grid.cols * gw, 3), dtype=np.uint8) if glow_on else None
    step = max(1, 4_000_000 // (ch * grid.out_w))
    split = 0.8 if glow_on else 1.0

    for r0 in range(0, grid.rows, step):
        r1 = min(grid.rows, r0 + step)
        n = r1 - r0
        masks = glyphs.masks[idx[r0:r1]]                                  # (n, cols, ch, cw) uint8
        strip = (masks[..., None].astype(np.uint16) * colors[r0:r1, :, None, None, :] + 127) // 255
        strip = np.ascontiguousarray(
            strip.astype(np.uint8).transpose(0, 2, 1, 3, 4).reshape(n * ch, grid.cols * cw, 3)
        )
        out[r0 * ch : r1 * ch] = strip
        if glow_on:
            small = Image.fromarray(strip).resize((grid.cols * gw, n * gh), Image.Resampling.BOX)
            low[r0 * gh : r1 * gh] = np.asarray(small, dtype=np.uint8)
        if progress:
            progress(split * r1 / grid.rows)

    if glow_on:
        glow = _glow_layer(low, cfg, gw)
        del low
        allowed = ~black
        for r0 in range(0, grid.rows, step):
            r1 = min(grid.rows, r0 + step)
            n = r1 - r0
            g = np.asarray(
                Image.fromarray(np.ascontiguousarray(glow[r0 * gh : r1 * gh])).resize(
                    (grid.out_w, n * ch), Image.Resampling.BICUBIC
                ),
                dtype=np.uint8,
            )
            mask = np.repeat(np.repeat(allowed[r0:r1], ch, axis=0), cw, axis=1)
            g = (g * mask[..., None]).astype(np.uint16)
            base = out[r0 * ch : r1 * ch].astype(np.uint16)
            out[r0 * ch : r1 * ch] = (base + g - (base * g + 127) // 255).astype(np.uint8)
            if progress:
                progress(split + (1.0 - split) * r1 / grid.rows)

    return Image.fromarray(out, "RGB")
