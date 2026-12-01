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
    tile_w, tile_h    - размер ячейки в пикселях "рабочего" изображения,
                        на котором идёт сравнение с глифами.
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
        """(ширина, высота) рабочего изображения."""
        return self.cols * self.tile_w, self.rows * self.tile_h

    @property
    def tile_area(self) -> int:
        return self.tile_w * self.tile_h

    def cells(self, arr: np.ndarray) -> np.ndarray:
        """Представление рабочего изображения как сетки ячеек.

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

    Пользовательских настроек на этом этапе нет: все значения подбираются
    автоматически или берутся отсюда. Позже ручные настройки можно будет
    добавить переопределением полей этого класса.
    """

    # --- пути ---
    font_path: Path = PROJECT_ROOT / "assets" / "fonts" / "DejaVuSansMono.ttf"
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
    max_source_pixels: int = 16_000_000   # более крупные оригиналы предварительно уменьшаются

    # --- подбор символов ---
    match_cell_w: int = 8             # ширина ячейки сравнения (высота выводится из пропорций)
    min_symbol_brightness: float = 0.35   # нижняя граница яркости символа (доля от максимума)

    tone_exponent: float = 0.5        # целевая яркость = L^exponent (1.0 - физически точно, <1 светлее)

    # --- чёрные области ---
    black_percentile: float = 97.0
    black_thr_min: float = 12.0       # пороги в шкале 0..255 (sRGB, максимум по каналам)
    black_thr_max: float = 20.0
    black_thr_margin: float = 12.0

    # --- предобработка ---
    local_contrast_sigma_cells: float = 6.0
    sharpen_sigma_px: float = 1.0

    # --- вывод ---
    write_glyph_stats: bool = True
    png_compress_level: int = 6
