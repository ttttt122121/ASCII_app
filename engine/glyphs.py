"""Палитра символов, шрифт Consolas Bold и маски глифов."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Палитра из референса app.py: порядок и состав менять нельзя, пробел первый.
RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"

EXPECTED_FAMILY = "Consolas"
EXPECTED_STYLE = "Bold"
FONT_FILE_NAME = "consolab.ttf"

FONT_INSTRUCTIONS = (
    "Нужен шрифт Consolas Bold (файл consolab.ttf). Он входит в состав Windows и обычно лежит в\n"
    "    C:\\Windows\\Fonts\\consolab.ttf\n"
    "Если файла нет, установите Consolas (пакет шрифтов Windows / Microsoft Office / Visual Studio).\n"
    "Подмена другим шрифтом (DejaVu, Consolas Regular) не допускается.\n"
    "Подробнее: assets/fonts/README.md"
)


class FontError(RuntimeError):
    """Шрифт отсутствует или не подходит."""


def resolve_font_path(font_path: Path | None) -> Path:
    """Возвращает путь к Consolas Bold: явный путь из конфигурации или стандартные папки Windows."""
    if font_path is not None:
        if Path(font_path).is_file():
            return Path(font_path)
        raise FontError(f"Файл шрифта не найден: {font_path}\n{FONT_INSTRUCTIONS}")

    candidates = []
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
    candidates.append(Path(windir) / "Fonts" / FONT_FILE_NAME)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(Path(local) / "Microsoft" / "Windows" / "Fonts" / FONT_FILE_NAME)
    for path in candidates:
        if path.is_file():
            return path
    searched = "\n".join(f"    {p}" for p in candidates)
    raise FontError(f"Consolas Bold не найден. Проверены:\n{searched}\n{FONT_INSTRUCTIONS}")


@lru_cache(maxsize=8)
def load_font(font_path: str, px: int) -> ImageFont.FreeTypeFont:
    path = Path(font_path)
    try:
        font = ImageFont.truetype(str(path), px, layout_engine=ImageFont.Layout.BASIC)
    except OSError as exc:
        raise FontError(f"Не удалось открыть шрифт {path}: {exc}\n{FONT_INSTRUCTIONS}") from exc

    family, style = font.getname()
    style_l = style.lower()
    if family != EXPECTED_FAMILY or "bold" not in style_l or "italic" in style_l or "oblique" in style_l:
        raise FontError(
            f"Ожидался {EXPECTED_FAMILY} {EXPECTED_STYLE}, а в файле {path} найден: {family} {style}.\n"
            f"{FONT_INSTRUCTIONS}"
        )
    advances = {round(font.getlength(ch), 3) for ch in RAMP}
    if len(advances) != 1:
        raise FontError(f"Шрифт {path} не моноширинный (разная ширина символов).")
    return font


def measure_cell(font_path: Path, px: int) -> tuple[int, int]:
    """Размер ячейки (ширина, высота) в пикселях для данного размера шрифта.

    Как в референсе: ширина - advance символа "M", высота - межстрочный шаг шрифта
    (аналог pygame get_linesize); если Pillow его не даёт, берётся ascent + descent.
    """
    font = load_font(str(font_path), px)
    ascent, descent = font.getmetrics()
    line = int(getattr(font.font, "height", 0) or 0)
    return max(1, round(font.getlength("M"))), max(ascent + descent, line)


@dataclass
class GlyphSet:
    font_px: int
    cell_w: int
    cell_h: int
    chars: str                # RAMP
    masks: np.ndarray         # (len(RAMP), cell_h, cell_w) uint8, альфа-маска глифа (0..255)
    density: np.ndarray       # (len(RAMP),) средняя плотность глифа, для статистики


def build_glyph_set(font_path: Path, font_px: int) -> GlyphSet:
    """Рисует глифы палитры тем же шрифтом, которым они будут отрисованы в PNG.

    Глиф рисуется от верхнего левого угла ячейки (как в референсе), антиалиасинг
    включён, маска - 8-битная альфа.
    """
    font = load_font(str(font_path), font_px)
    cell_w, cell_h = measure_cell(font_path, font_px)

    masks = np.zeros((len(RAMP), cell_h, cell_w), dtype=np.uint8)
    for i, ch in enumerate(RAMP):
        img = Image.new("L", (cell_w, cell_h), 0)
        ImageDraw.Draw(img).text((0, 0), ch, font=font, fill=255)
        masks[i] = np.asarray(img, dtype=np.uint8)

    return GlyphSet(
        font_px=font_px,
        cell_w=cell_w,
        cell_h=cell_h,
        chars=RAMP,
        masks=masks,
        density=masks.reshape(len(RAMP), -1).mean(axis=1) / 255.0,
    )
