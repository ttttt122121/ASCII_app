"""Анализ фотографии: статистика, автоматические параметры и план сетки."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .config import EngineConfig, GridLayout
from .glyphs import measure_cell

_ANALYSIS_LONG_SIDE = 768


@dataclass
class ImageStats:
    width: int
    height: int
    detail: float             # 0 (гладкое изображение) .. 1 (очень детальное)
    black_threshold: float    # порог "практически чёрного", шкала 0..255
    highlight_gain: float     # множитель яркости (>=1), чтобы светлые места не были тусклыми
    local_contrast: float     # сила локального контраста
    sharpen: float            # сила повышения резкости
    saturation_gain: float    # лёгкое усиление насыщенности


def analyze(img: Image.Image, cfg: EngineConfig) -> ImageStats:
    """Вычисляет статистику и автоматические параметры обработки.

    Все формулы здесь - эвристики первого этапа; их нужно проверять на реальных
    фотографиях.
    """
    w, h = img.size
    scale = _ANALYSIS_LONG_SIDE / max(w, h)
    small = img if scale >= 1 else img.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BOX
    )
    arr = np.asarray(small, dtype=np.uint8)
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)

    # порог чёрного: уровень шума самых тёмных пикселей + запас, в жёстких границах
    floor = float(np.percentile(mx, 2.0))
    thr = float(np.clip(floor + cfg.black_thr_margin, cfg.black_thr_min, cfg.black_thr_max))

    visible = mx > thr
    if visible.sum() < 100:
        visible = np.ones_like(visible)

    luma = (arr.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)) / 255.0
    gx = np.abs(np.diff(luma, axis=1))[:-1, :]
    gy = np.abs(np.diff(luma, axis=0))[:, :-1]
    grad = np.sqrt(gx * gx + gy * gy)
    vis = visible[:-1, :-1]
    g_mean = float(grad[vis].mean()) if vis.any() else 0.0
    detail = float(np.clip((g_mean - 0.015) / (0.07 - 0.015), 0.0, 1.0))

    hi = float(np.percentile(luma[visible], 99.7)) if visible.any() else 1.0
    gain = float(np.clip(0.97 / hi, 1.0, 1.35)) if hi > 0.05 else 1.0

    mxv = mx[visible].astype(np.float32)
    sat = (mxv - mn[visible].astype(np.float32)) / np.maximum(mxv, 1.0)
    sat_mean = float(sat.mean()) if sat.size else 0.0
    sat_gain = 1.0 + 0.2 * (1.0 - float(np.clip(sat_mean / 0.5, 0.0, 1.0)))

    return ImageStats(
        width=w,
        height=h,
        detail=detail,
        black_threshold=thr,
        highlight_gain=gain,
        local_contrast=0.35 - 0.15 * detail,
        sharpen=0.30 + 0.40 * (1.0 - detail),
        saturation_gain=sat_gain,
    )


def _make_grid(cfg: EngineConfig, stats: ImageStats, cols: int, font_px: int) -> GridLayout:
    cw, ch = measure_cell(cfg.font_path, font_px)
    rows = max(1, round(cols * cw * stats.height / (stats.width * ch)))
    tw = cfg.match_cell_w
    th = max(1, round(tw * ch / cw))
    return GridLayout(cols=cols, rows=rows, cell_w=cw, cell_h=ch, tile_w=tw, tile_h=th)


def plan_grid(stats: ImageStats, cfg: EngineConfig) -> tuple[GridLayout, int]:
    """Подбирает число символов в сетке и размер шрифта в PNG.

    Число символов зависит от детальности и разрешения оригинала. Размер шрифта
    выбирается отдельно: он определяет только чёткость символов в PNG и размер
    файла и не добавляет деталей.
    """
    detail_cols = round(cfg.min_cols + stats.detail * (cfg.max_cols - cfg.min_cols))
    src_cap = stats.width // cfg.min_src_px_per_cell
    cols = int(max(8, min(detail_cols, src_cap, cfg.max_cols)))

    while True:
        # наименьший шрифт, при котором PNG не уже оригинала
        font_px = cfg.max_font_px
        for px in range(cfg.min_font_px, cfg.max_font_px + 1):
            if measure_cell(cfg.font_path, px)[0] * cols >= stats.width:
                font_px = px
                break
        # при превышении лимита сначала уменьшаем шрифт, потом число символов
        while True:
            grid = _make_grid(cfg, stats, cols, font_px)
            if grid.out_pixels <= cfg.max_output_pixels or font_px <= cfg.hard_min_font_px:
                break
            font_px -= 1
        if grid.out_pixels <= cfg.max_output_pixels or cols <= 8:
            return grid, font_px
        cols = max(8, int(cols * 0.95))
