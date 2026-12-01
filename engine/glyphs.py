"""Шрифт и набор из 95 печатных ASCII-глифов (коды 32..126)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PRINTABLE = "".join(chr(c) for c in range(32, 127))   # 95 символов, индекс 0 - пробел
EXPECTED_FAMILY = "DejaVu Sans Mono"

FONT_INSTRUCTIONS = (
    "Скачайте DejaVu Sans Mono: https://dejavu-fonts.github.io/ -> архив dejavu-fonts-ttf-2.37.zip.\n"
    "Возьмите из архива файл ttf/DejaVuSansMono.ttf (не Bold и не Oblique) и положите его сюда:\n"
    "    assets/fonts/DejaVuSansMono.ttf\n"
    "Подробнее: assets/fonts/README.md"
)


class FontError(RuntimeError):
    """Шрифт отсутствует или не подходит."""


@lru_cache(maxsize=8)
def load_font(font_path: str, px: int) -> ImageFont.FreeTypeFont:
    path = Path(font_path)
    if not path.is_file():
        raise FontError(f"Файл шрифта не найден: {path}\n{FONT_INSTRUCTIONS}")
    try:
        font = ImageFont.truetype(str(path), px, layout_engine=ImageFont.Layout.BASIC)
    except OSError as exc:
        raise FontError(f"Не удалось открыть шрифт {path}: {exc}\n{FONT_INSTRUCTIONS}") from exc

    family, style = font.getname()
    if family != EXPECTED_FAMILY or style.lower() not in ("book", "regular"):
        raise FontError(
            f"Ожидался {EXPECTED_FAMILY} Regular, а в файле {path} найден: {family} {style}.\n"
            f"{FONT_INSTRUCTIONS}"
        )
    advances = {round(font.getlength(ch), 3) for ch in PRINTABLE}
    if len(advances) != 1:
        raise FontError(f"Шрифт {path} не моноширинный (разная ширина символов).")
    return font


def measure_cell(font_path: Path, px: int) -> tuple[int, int]:
    """Размер ячейки (ширина, высота) в пикселях для данного размера шрифта."""
    font = load_font(str(font_path), px)
    ascent, descent = font.getmetrics()
    return max(1, round(font.getlength("M"))), ascent + descent


@dataclass
class GlyphSet:
    font_px: int
    cell_w: int
    cell_h: int
    chars: str                    # 95 символов; индекс 0 - пробел
    render_masks: np.ndarray      # (95, cell_h, cell_w) float32, покрытие 0..1 - для PNG
    match_masks: np.ndarray       # (95, tile_h*tile_w) float64 - для сравнения с фотографией
    density: np.ndarray           # (95,) средняя плотность (покрытие) глифа в ячейке

    @property
    def tone_scale(self) -> float:
        """Плотность самого плотного глифа: максимум яркости, достижимый ячейкой."""
        return float(self.density[1:].max())


def build_glyph_set(font_path: Path, font_px: int, tile_w: int, tile_h: int) -> GlyphSet:
    """Рисует все 95 глифов и готовит их маски.

    Маска для сравнения - тот же глиф, что попадёт в PNG, усреднённый
    (по площади) до размера ячейки сравнения tile_w x tile_h.
    """
    font = load_font(str(font_path), font_px)
    cell_w, cell_h = measure_cell(font_path, font_px)

    render = np.zeros((len(PRINTABLE), cell_h, cell_w), dtype=np.float32)
    match = np.zeros((len(PRINTABLE), tile_h * tile_w), dtype=np.float64)
    for i, ch in enumerate(PRINTABLE):
        img = Image.new("L", (cell_w, cell_h), 0)
        ImageDraw.Draw(img).text((0, 0), ch, font=font, fill=255)
        arr = np.asarray(img, dtype=np.uint8)
        render[i] = arr.astype(np.float32) / 255.0
        small = img.resize((tile_w, tile_h), Image.Resampling.BOX)
        match[i] = (np.asarray(small, dtype=np.float64) / 255.0).ravel()

    return GlyphSet(
        font_px=font_px,
        cell_w=cell_w,
        cell_h=cell_h,
        chars=PRINTABLE,
        render_masks=render,
        match_masks=match,
        density=render.reshape(len(PRINTABLE), -1).mean(axis=1).astype(np.float64),
    )
