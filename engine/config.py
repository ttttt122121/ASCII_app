"""Конфигурация движка и геометрия сетки символов."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class GridLayout:
    """Сетка символов.

    cols, rows        - число символов по горизонтали / вертикали.
    cell_w, cell_h    - размер ячейки в пикселях готового PNG.
    tile_w, tile_h    - размер "пробы" одной ячейки в пикселях; на пробе определяется,
                        чёрная ли ячейка (на самих цветах и символах не используется).
    """

    cols: int
    rows: int
    cell_w: int
    cell_h: int
    tile_w: int
    tile_h: int

    @property
    def out_w(self) -> int:
        return self.cols * self.cell_w

    @property
    def out_h(self) -> int:
        return self.rows * self.cell_h

    @property
    def out_pixels(self) -> int:
        return self.out_w * self.out_h

    @property
    def tile_size(self) -> tuple[int, int]:
        """(ширина, высота) изображения проб."""
        return self.cols * self.tile_w, self.rows * self.tile_h

    @property
    def tile_area(self) -> int:
        return self.tile_w * self.tile_h

    def cells(self, arr: np.ndarray) -> np.ndarray:
        """Представление изображения проб как сетки ячеек.

        arr: (rows*tile_h, cols*tile_w, ...) - C-непрерывный массив
        (допускается срез по целым строкам ячеек).
        Возвращает вид (rows, cols, tile_h, tile_w, ...) без копирования.
        """
        rows = arr.shape[0] // self.tile_h
        rest = arr.shape[2:]
        view = arr.reshape(rows, self.tile_h, self.cols, self.tile_w, *rest)
        return np.moveaxis(view, 2, 1)


@dataclass
class EngineConfig:
    """Внутренние параметры движка.

    Пользовательских настроек на этом этапе нет: значения берутся отсюда или
    подбираются автоматически.
    """

    # --- пути ---
    font_path: Path | None = None     # None: Consolas Bold из папки шрифтов Windows
    output_dir: Path = PROJECT_ROOT / "output"

    # --- сетка символов ---
    min_cols: int = 120
    max_cols: int = 480
    min_src_px_per_cell: int = 4      # не меньше стольких пикселей оригинала на ячейку по ширине

    # --- размер символов в PNG (не влияет на число символов в сетке) ---
    min_font_px: int = 16
    max_font_px: int = 36
    hard_min_font_px: int = 12        # нижняя граница при превышении лимита мегапикселей
    max_output_pixels: int = 50_000_000

    # --- параметры референса app.py ---
    color_levels: int = 24
    white_lift: float = 0.7
    saturation: float = 1.25
    contrast: float = 1.12
    brightness: float = 8
    symbol_gamma: float = 0.72        # index = round(gray ** gamma * (len(RAMP) - 1))

    # --- чёрные области ---
    black_probe_w: int = 4            # ширина пробы ячейки (высота выводится из пропорций)
    black_percentile: float = 97.0
    black_thr_min: float = 12.0       # пороги в шкале 0..255 (sRGB, максимум по каналам)
    black_thr_max: float = 20.0
    black_thr_margin: float = 12.0

    # --- свечение (glow) ---
    glow_strength: float = 2.2        # общий множитель; 0 выключает свечение
    glow_sigmas_cells: tuple[float, float] = (0.8, 2.2)   # радиусы размытия в ширинах ячейки
    glow_weights: tuple[float, float] = (0.6, 0.4)
    glow_wide_sigma_cells: float = 5.0    # широкое размытие, которое вычитается (убирает сплошную дымку)
    glow_wide_weight: float = 0.9
    glow_px_w: int = 3                # ширина ячейки в слое свечения (px); высота по пропорциям

    # --- анимация (GIF / MP4) ---
    anim_mp4_max_pixels: int = 2_100_000       # лимит размера кадра MP4 (около 1080p)
    anim_gif_max_pixels: int = 1_000_000       # лимит размера кадра GIF
    anim_gif_min_pixels: int = 250_000         # ниже этого размер кадра GIF не уменьшается
    anim_gif_memory_budget: int = 900_000_000  # байт: все кадры GIF Pillow держит в памяти до записи
    gif_max_fps: float = 20.0                  # частота GIF при конвертации из видео
    mp4_crf: int = 18
    mp4_preset: str = "medium"
    workers: int = 0                           # потоков обработки кадров: 0 = авто (до 4)

    # --- вывод ---
    write_glyph_stats: bool = True
    png_compress_level: int = 6
