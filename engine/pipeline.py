"""Оркестрация этапов: фотография -> ASCII PNG."""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .analysis import GridDecision, analyze, plan_grid_explained
from .color import adjust_cells, black_cells, quantize_colors
from .config import MODE_LABELS, EngineConfig, GridLayout, output_tag
from .glyphs import GlyphSet, build_glyph_set, resolve_font_path
from .matcher import select_symbols
from .preprocess import build_cells, load_image
from .renderer import render_image


@dataclass
class EngineResult:
    output_path: Path
    stats_path: Path | None
    grid: GridLayout
    glyph_counts: dict[str, int]     # символ -> сколько раз использован (включая пробелы)
    elapsed: float


def glyph_usage(idx: np.ndarray, glyphs: GlyphSet) -> dict[str, int]:
    """Статистика использования каждого символа палитры RAMP."""
    counts = np.bincount(idx.ravel(), minlength=len(glyphs.chars))
    return {ch: int(counts[i]) for i, ch in enumerate(glyphs.chars)}


def write_glyph_stats(path: Path, counts: dict[str, int], glyphs: GlyphSet) -> None:
    drawn = sum(n for ch, n in counts.items() if ch != " ")
    total = sum(counts.values())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "char", "count", "share_of_all_cells", "share_of_drawn", "glyph_density"])
        for i, ch in enumerate(glyphs.chars):
            n = counts[ch]
            w.writerow([
                ord(ch),
                "SPACE" if ch == " " else ch,
                n,
                f"{n / total:.6f}",
                "" if ch == " " else f"{n / max(drawn, 1):.6f}",
                f"{glyphs.density[i]:.4f}",
            ])


def describe_plan(cfg: EngineConfig, grid: GridLayout, d: GridDecision) -> list[str]:
    """Строки лога: режим и почему сетка получилась именно такой."""
    lines = [f"      режим: {MODE_LABELS.get(cfg.detail_mode, cfg.detail_mode)}"]
    if d.photo_grid:
        lines.append(f"      колонки: постоянная сетка {d.detail_cols}, по оригиналу {d.src_cap}, "
                     f"максимум {d.max_cols} -> {d.cols_initial} (ограничило: {d.limiter}); шрифт {cfg.min_font_px} px")
    else:
        lines.append(f"      колонки: по детальности {d.detail_cols}, по разрешению оригинала {d.src_cap} "
                     f"(не меньше {cfg.min_src_px_per_cell} px на символ), максимум {d.max_cols} "
                     f"-> {d.cols_initial} (ограничило: {d.limiter})")
    if d.pixel_limit_applied:
        lines.append(f"      лимит размера кадра {d.pixel_limit / 1e6:.1f} МП: шрифт {d.font_initial} -> {d.font_px} px, "
                     f"колонок {d.cols_initial} -> {d.cols_final}")
    else:
        lines.append(f"      лимит размера кадра {d.pixel_limit / 1e6:.1f} МП сетку не ограничивал")
    lines.append(f"      сетка {grid.cols}x{grid.rows} = {grid.cols * grid.rows} символов, "
                 f"ячейка {grid.cell_w}x{grid.cell_h} px, кадр {grid.out_w}x{grid.out_h} "
                 f"({grid.out_pixels / 1e6:.1f} МП)")
    return lines


def convert_frame(
    img: Image.Image,
    black_threshold: float,
    grid: GridLayout,
    glyphs: GlyphSet,
    cfg: EngineConfig,
    log: Callable[[str], None] | None = None,
    progress: Callable[[float], None] | None = None,
) -> tuple[Image.Image, np.ndarray]:
    """Преобразует одно изображение в ASCII-изображение с готовой сеткой и глифами.

    Единая точка обработки: через неё идут и фотографии, и каждый кадр GIF/видео.
    Возвращает (изображение, индексы символов).
    """
    say = log or (lambda message: None)

    say("[3/6] Уменьшение до размера сетки")
    cells = build_cells(img, grid)

    say("[4/6] Чёрные области и цветовая обработка")
    black = black_cells(cells.dark_ref, grid, black_threshold, cfg)
    del cells.dark_ref
    adjusted = adjust_cells(cells.small, cfg)
    del cells
    say(f"      чёрных ячеек: {black.mean() * 100:.1f}%")

    say("[5/6] Выбор символов по яркости и квантование цветов")
    idx = select_symbols(adjusted, black, cfg)
    colors = quantize_colors(adjusted, cfg.color_levels)
    colors[black] = 0
    del adjusted

    say("[6/6] Отрисовка, свечение и сохранение PNG")
    image = render_image(idx, colors, black, glyphs, grid, cfg, progress)
    return image, idx


def fit_output_size(width: int, height: int, max_side: int | None) -> tuple[int, int]:
    """Размер кадра GIF-анимации: пропорциональное уменьшение до max_side по большей стороне.

    Без ограничения или если кадр уже помещается, размер не меняется. Результат всегда с чётными сторонами
    (требование yuv420p), меньшая сторона округляется до ближайшего чётного числа)."""
    if not max_side or max(width, height) <= max_side:
        return width, height
    long_side = max(2, max_side // 2 * 2)
    scale = long_side / max(width, height)
    if width >= height:
        return long_side, max(2, round(height * scale / 2) * 2)
    return max(2, round(width * scale / 2) * 2), long_side


def output_size(grid: GridLayout, cfg: EngineConfig) -> tuple[int, int]:
    """Итоговый размер кадра анимации с учётом cfg.frame_max_side. Им же создаётся кодировщик."""
    return fit_output_size(grid.out_w, grid.out_h, cfg.frame_max_side)


def plan_animation(
    first: Image.Image, cfg: EngineConfig, max_pixels: int, log: Callable[[str], None] | None = None,
    fixed_density: bool = False, max_side: int | None = None,
) -> tuple[EngineConfig, GridLayout, GlyphSet, float]:
    """Параметры для всей анимации - один раз, по первому кадру.

    Возвращает конфигурацию с лимитом размера кадра для анимации, сетку, глифы и
    порог чёрного. Дальше они не меняются, поэтому масштаб символов и граница
    "чёрного" остаются постоянными и не мерцают от кадра к кадру.

    fixed_density=True: постоянная сетка режима (photo_cols колонок: Standard 75, Detailed 150, шрифт 16 px,
    не больше ширина кадра // min_src_px_per_cell), как у фотографий, а не детальность кадра - так
    планируются MP4 и GIF->MP4.

    max_side (только GIF-анимации): готовый кадр пропорционально уменьшается, чтобы большая сторона не превышала
    max_side (Telegram Android считает анимацию больше 1280 px обычным видео). Сетка, число колонок, шрифт и
    глифы не меняются - уменьшается только итоговое изображение кадра (см. render_frame и output_size).
    """
    acfg = replace(cfg, max_output_pixels=max_pixels, frame_max_side=max_side)
    font_file = resolve_font_path(acfg.font_path)
    stats = analyze(first, acfg)
    grid, font_px, decision = plan_grid_explained(stats, acfg, font_file, fixed_density)
    glyphs = build_glyph_set(font_file, font_px)
    if log:
        log(f"      исходный кадр {stats.width}x{stats.height}, детальность {stats.detail:.2f}, "
            f"порог чёрного {stats.black_threshold:.0f}/255")
        for line in describe_plan(acfg, grid, decision):
            log(line)
        out = output_size(grid, acfg)
        if out != (grid.out_w, grid.out_h):
            log(f"      кадр GIF-анимации {grid.out_w}x{grid.out_h} уменьшается до {out[0]}x{out[1]} "
                f"(максимум {max_side} px по большей стороне, пропорции сохраняются)")
    return acfg, grid, glyphs, stats.black_threshold


def render_frame(
    img: Image.Image, grid: GridLayout, glyphs: GlyphSet, cfg: EngineConfig, black_threshold: float
) -> Image.Image:
    """Кадр анимации: та же обработка, что у фотографии, но без повторного анализа кадра."""
    image, _ = convert_frame(img, black_threshold, grid, glyphs, cfg)
    size = output_size(grid, cfg)                      # только GIF-анимации: cfg.frame_max_side задаёт plan_animation
    if size != image.size:
        image = image.resize(size, Image.LANCZOS)
    return image


def run(input_path: Path, cfg: EngineConfig | None = None, log: Callable[[str], None] = print) -> EngineResult:
    cfg = cfg or EngineConfig()
    input_path = Path(input_path)
    t0 = time.perf_counter()

    log(f"Начало обработки: {input_path}")

    log("[1/6] Загрузка и анализ изображения")
    font_file = resolve_font_path(cfg.font_path)
    img = load_image(input_path)
    stats = analyze(img, cfg)
    log(f"      исходник {stats.width}x{stats.height}, детальность {stats.detail:.2f}, "
        f"порог чёрного {stats.black_threshold:.0f}/255")

    log("[2/6] Планирование сетки и подготовка глифов")
    grid, font_px, decision = plan_grid_explained(stats, cfg, font_file, photo_grid=True)
    glyphs = build_glyph_set(font_file, font_px)
    for line in describe_plan(cfg, grid, decision):
        log(line)

    last = [-1]

    def progress(frac: float) -> None:
        step = int(frac * 4)
        if step > last[0] and frac < 1.0:
            last[0] = step
            log(f"      отрисовка: {int(frac * 100)}%")

    image, idx = convert_frame(img, stats.black_threshold, grid, glyphs, cfg, log, progress)
    del img
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.output_dir / f"{input_path.stem}_ascii{output_tag(cfg)}.png"
    image.save(out_path, format="PNG", compress_level=cfg.png_compress_level)

    counts = glyph_usage(idx, glyphs)
    stats_path = None
    if cfg.write_glyph_stats:
        stats_path = cfg.output_dir / f"{input_path.stem}_ascii{output_tag(cfg)}_glyph_stats.csv"
        write_glyph_stats(stats_path, counts, glyphs)

    elapsed = time.perf_counter() - t0
    used = sum(1 for ch, n in counts.items() if n and ch != " ")
    log(f"Готово за {elapsed:.1f} с. Использовано различных символов: {used} из {len(glyphs.chars) - 1}.")
    log(f"Результат: {out_path}")
    if stats_path:
        log(f"Статистика символов: {stats_path}")
    return EngineResult(out_path, stats_path, grid, counts, elapsed)
