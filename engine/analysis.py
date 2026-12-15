"""Анализ фотографии: статистика, порог чёрного и план сетки."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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


def analyze(img: Image.Image, cfg: EngineConfig) -> ImageStats:
    """Статистика для автоматического подбора сетки и порога чёрного (эвристики)."""
    w, h = img.size
    scale = _ANALYSIS_LONG_SIDE / max(w, h)
    small = img if scale >= 1 else img.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BOX
    )
    arr = np.asarray(small, dtype=np.uint8)
    mx = arr.max(axis=2)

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

    return ImageStats(width=w, height=h, detail=detail, black_threshold=thr)


def _make_grid(cfg: EngineConfig, stats: ImageStats, cols: int, font_px: int, font_file: Path) -> GridLayout:
    cw, ch = measure_cell(font_file, font_px)
    rows = max(1, round(cols * cw * stats.height / (stats.width * ch)))
    tw = cfg.black_probe_w
    th = max(1, round(tw * ch / cw))
    return GridLayout(cols=cols, rows=rows, cell_w=cw, cell_h=ch, tile_w=tw, tile_h=th)


@dataclass
class GridDecision:
    """Почему сетка получилась такой: для логов и диагностики."""

    detail_cols: int      # колонок по детальности изображения
    src_cap: int          # колонок по разрешению оригинала (min_src_px_per_cell)
    max_cols: int         # верхняя граница колонок
    cols_initial: int     # выбрано до учёта лимита размера кадра
    limiter: str          # что ограничило число колонок до лимита размера кадра
    font_initial: int     # размер шрифта до учёта лимита размера кадра
    font_px: int
    cols_final: int
    pixel_limit: int      # лимит размера кадра, пикселей
    photo_grid: bool = False   # постоянная сетка фото или видео (detail_cols - это cfg.photo_cols)

    @property
    def pixel_limit_applied(self) -> bool:
        return self.font_px != self.font_initial or self.cols_final != self.cols_initial


def plan_grid_explained(stats: ImageStats, cfg: EngineConfig, font_file: Path,
                        fixed_density: bool = False, photo_grid: bool = False) -> tuple[GridLayout, int, GridDecision]:
    """Подбирает число символов в сетке и размер шрифта в PNG и объясняет выбор.

    Число символов зависит от детальности и разрешения оригинала. Размер шрифта
    выбирается отдельно: он определяет только чёткость символов в PNG и размер
    файла и не добавляет деталей.

    fixed_density=True (MP4 и GIF->MP4): та же постоянная сетка, что у фотографий, - cfg.photo_cols колонок
    (Standard 75, Detailed 150) и постоянный шрифт cfg.min_font_px (16 px) независимо от разрешения кадра;
    детальность кадра не учитывается, строки пропорциональны кадру. Ограничение по оригиналу -
    ширина кадра // min_src_px_per_cell (Standard 4 px на символ, Detailed 2 px): у кадров не уже
    300 px колонок ровно 75 / 150, а у более узких сетка уменьшается пропорционально ширине, сохраняя
    соотношение 2:1, так что Detailed всегда плотнее Standard. Лимит размера кадра работает как у фото.

    photo_grid=True (фотографии): постоянная сетка независимо от разрешения оригинала - cfg.photo_cols
    колонок (Standard 75, Detailed 150) и постоянный шрифт cfg.min_font_px (Consolas Bold 16 px, ячейка
    9x19), строки пропорциональны оригиналу. Детальность на число колонок и размер шрифта не влияет.
    Единственное ограничение по оригиналу: колонок не больше его ширины в пикселях (не меньше одного
    пикселя на колонку), чтобы маленькие фотографии не увеличивались искусственно; у больших фотографий
    число колонок равно целевому. Лимит размера кадра (max_output_pixels) по-прежнему соблюдается: при его
    превышении шрифт уменьшается до hard_min_font_px, затем число колонок.

    По умолчанию (оба флага выключены) расчёт прежний, по детальности: так планируется настоящий GIF.
    """
    fixed_grid = photo_grid or fixed_density                      # постоянная сетка: фото и видео
    if fixed_grid:
        detail_cols = cfg.photo_cols
    else:
        detail_cols = round(cfg.min_cols + stats.detail * (cfg.max_cols - cfg.min_cols))
    if photo_grid:
        src_cap = stats.width                                     # не больше одной колонки на пиксель ширины
        cols = int(max(8, min(detail_cols, src_cap, cfg.max_cols)))
        limits = {"постоянная сетка фото": detail_cols, "ширина оригинала": src_cap, "максимум колонок": cfg.max_cols}
    else:
        src_cap = stats.width // cfg.min_src_px_per_cell
        cols = int(max(8, min(detail_cols, src_cap, cfg.max_cols)))
        limits = {"детальность": detail_cols, "разрешение оригинала": src_cap, "максимум колонок": cfg.max_cols}
        if fixed_density:
            del limits["детальность"]
            limits = {"постоянная сетка видео": detail_cols, **limits}   # детальность кадра не участвует
    lowest = min(limits.values())
    limiter = "минимум 8 колонок" if lowest < 8 else " и ".join(k for k, v in limits.items() if v == lowest)
    cols_initial = cols
    font_initial: int | None = None

    while True:
        if fixed_grid:
            font_px = cfg.min_font_px                 # постоянный шрифт: не растёт с разрешением оригинала
        else:
            # наименьший шрифт, при котором PNG не уже оригинала
            font_px = cfg.max_font_px
            for px in range(cfg.min_font_px, cfg.max_font_px + 1):
                if measure_cell(font_file, px)[0] * cols >= stats.width:
                    font_px = px
                    break
        if font_initial is None:
            font_initial = font_px
        # при превышении лимита сначала уменьшаем шрифт, потом число символов
        while True:
            grid = _make_grid(cfg, stats, cols, font_px, font_file)
            if grid.out_pixels <= cfg.max_output_pixels or font_px <= cfg.hard_min_font_px:
                break
            font_px -= 1
        if grid.out_pixels <= cfg.max_output_pixels or cols <= 8:
            decision = GridDecision(detail_cols, src_cap, cfg.max_cols, cols_initial, limiter,
                                    font_initial, font_px, cols, cfg.max_output_pixels, fixed_grid)
            return grid, font_px, decision
        cols = max(8, int(cols * 0.95))


def plan_grid(stats: ImageStats, cfg: EngineConfig, font_file: Path) -> tuple[GridLayout, int]:
    """Сетка и размер шрифта (без объяснения; см. plan_grid_explained)."""
    grid, font_px, _ = plan_grid_explained(stats, cfg, font_file)
    return grid, font_px
