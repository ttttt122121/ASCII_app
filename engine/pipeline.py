"""Оркестрация этапов: фотография -> ASCII PNG."""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .analysis import analyze, plan_grid
from .color import black_cells, cell_colors, tone_map
from .config import EngineConfig, GridLayout
from .glyphs import GlyphSet, build_glyph_set
from .matcher import match_glyphs
from .preprocess import build_tiles, load_image
from .renderer import render_image


@dataclass
class EngineResult:
    output_path: Path
    stats_path: Path | None
    grid: GridLayout
    glyph_counts: dict[str, int]     # символ -> сколько раз использован (включая пробелы)
    elapsed: float


def glyph_usage(idx: np.ndarray, glyphs: GlyphSet) -> dict[str, int]:
    """Статистика использования каждого из 95 символов."""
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


def run(input_path: Path, cfg: EngineConfig | None = None, log: Callable[[str], None] = print) -> EngineResult:
    cfg = cfg or EngineConfig()
    input_path = Path(input_path)
    t0 = time.perf_counter()

    log(f"Начало обработки: {input_path}")

    log("[1/6] Загрузка и анализ изображения")
    img = load_image(input_path)
    stats = analyze(img, cfg)
    log(f"      исходник {stats.width}x{stats.height}, детальность {stats.detail:.2f}, "
        f"порог чёрного {stats.black_threshold:.0f}/255")

    log("[2/6] Планирование сетки и подготовка глифов")
    grid, font_px = plan_grid(stats, cfg)
    glyphs = build_glyph_set(cfg.font_path, font_px, grid.tile_w, grid.tile_h)
    log(f"      сетка {grid.cols}x{grid.rows} символов, ячейка {grid.cell_w}x{grid.cell_h} px, "
        f"PNG {grid.out_w}x{grid.out_h} ({grid.out_pixels / 1e6:.1f} МП)")

    log("[3/6] Подготовка рабочего изображения")
    tiles = build_tiles(img, grid, stats, cfg)
    del img

    # Самый плотный глиф закрывает лишь часть ячейки, поэтому ячейка не может быть
    # ярче tone_scale. Целевую яркость масштабируем так, чтобы белое = самый плотный
    # глиф с полной яркостью: все тона сохраняют различимость (иначе светлая половина
    # диапазона слиплась бы в один потолок, и подбор по форме терял смысл). Показатель
    # tone_exponent < 1 дополнительно поднимает средние тона.
    tone_map(tiles.lin, cfg.tone_exponent, glyphs.tone_scale)

    log("[4/6] Чёрные области и подбор символов")
    black = black_cells(tiles.dark_ref, grid, stats.black_threshold, cfg)
    del tiles.dark_ref
    idx = match_glyphs(tiles.lin, black, glyphs, grid, cfg)
    log(f"      чёрных ячеек: {black.mean() * 100:.1f}%")

    log("[5/6] Цвета символов")
    colors = cell_colors(tiles.lin, idx, black, glyphs, grid, cfg, stats.saturation_gain)
    del tiles

    log("[6/6] Отрисовка и сохранение PNG")
    last = [-1]

    def progress(frac: float) -> None:
        step = int(frac * 4)
        if step > last[0] and frac < 1.0:
            last[0] = step
            log(f"      отрисовка: {int(frac * 100)}%")

    image = render_image(idx, colors, glyphs, grid, progress)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.output_dir / f"{input_path.stem}_ascii.png"
    image.save(out_path, format="PNG", compress_level=cfg.png_compress_level)

    counts = glyph_usage(idx, glyphs)
    stats_path = None
    if cfg.write_glyph_stats:
        stats_path = cfg.output_dir / f"{input_path.stem}_ascii_glyph_stats.csv"
        write_glyph_stats(stats_path, counts, glyphs)

    elapsed = time.perf_counter() - t0
    used = sum(1 for ch, n in counts.items() if n and ch != " ")
    log(f"Готово за {elapsed:.1f} с. Использовано различных символов: {used} из 94.")
    log(f"Результат: {out_path}")
    if stats_path:
        log(f"Статистика символов: {stats_path}")
    return EngineResult(out_path, stats_path, grid, counts, elapsed)
