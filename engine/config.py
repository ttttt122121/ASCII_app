"""Конфигурация движка и геометрия сетки символов."""
from __future__ import annotations

from dataclasses import dataclass, replace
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
    photo_cols: int = 75              # фото и видео (MP4, GIF->MP4): постоянное число колонок независимо от разрешения

    # --- размер символов в PNG (не влияет на число символов в сетке) ---
    min_font_px: int = 16             # у фотографий это постоянный размер шрифта (Consolas Bold 16 px, ячейка 9x19)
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
    gif_max_seconds: float = 5.0               # максимальная длительность выходного GIF (GIF -> MP4 и MP4 -> GIF)
    gif_max_frame_side: int = 1280             # GIF-анимации (MP4 без звука для Telegram Animation): максимум пикселей по большей
                                               # стороне кадра; Telegram Android показывает анимацию больше 1280 px как обычное видео
    frame_max_side: int | None = None          # служебное: ставит plan_animation для GIF-анимаций; None - кадр не ограничивается
    mp4_crf: int = 18
    mp4_preset: str = "medium"
    workers: int = 0                           # потоков обработки кадров: 0 = авто (до 4)

    # --- режим детализации (см. config_for_mode) ---
    detail_mode: str = "standard"     # "standard" | "detailed"
    gif_stream_writer: bool = False   # потоковая запись GIF: память не зависит от числа кадров

    # --- вывод ---
    write_glyph_stats: bool = True
    png_compress_level: int = 6


# ----------------------------------------------------------------------------- режимы детализации

STANDARD = "standard"
DETAILED = "detailed"
MODE_LABELS = {STANDARD: "Стандартный", DETAILED: "Детализированный"}
# Суффикс имени результата: стандартный режим пишет "имя_ascii.*" как раньше, детализированный
# "имя_ascii_detailed.*", чтобы результаты разных режимов не перезаписывали друг друга.
OUTPUT_TAGS = {STANDARD: "", DETAILED: "_detailed"}


def output_tag(cfg: "EngineConfig") -> str:
    return OUTPUT_TAGS.get(cfg.detail_mode, "")

# Стандартный режим - значения по умолчанию EngineConfig (пустой набор: ничего не переопределяется).
# Детализированный: в 1.5 раза больше колонок при любой детальности (180/720 против 120/480),
# ограничение по оригиналу 2 px на символ вместо 4, больший лимит размера кадра для MP4 (4K UHD,
# 3840x2160) и GIF, потоковая запись GIF.
DETAIL_PRESETS: dict[str, dict] = {
    STANDARD: {},
    DETAILED: {
        "min_cols": 180,
        "max_cols": 720,
        "min_src_px_per_cell": 2,
        "photo_cols": 150,
        "anim_mp4_max_pixels": 8_294_400,
        "anim_gif_max_pixels": 5_000_000,
        "gif_stream_writer": True,
    },
}


def config_for_mode(mode: str, base: EngineConfig | None = None) -> EngineConfig:
    """Конфигурация для режима детализации.

    Параметры, которыми управляют режимы, берутся из пресета режима либо возвращаются к
    значениям по умолчанию; всё остальное (пути, шрифт и т.п.) копируется из base.
    Единственная точка выбора режима: интерфейс (консоль, бот) только передаёт имя режима.
    """
    if mode not in DETAIL_PRESETS:
        raise ValueError(f"Неизвестный режим детализации: {mode!r}")
    defaults = EngineConfig()
    controlled = {key for preset in DETAIL_PRESETS.values() for key in preset}
    values = {key: DETAIL_PRESETS[mode].get(key, getattr(defaults, key)) for key in controlled}
    return replace(base or EngineConfig(), detail_mode=mode, **values)
