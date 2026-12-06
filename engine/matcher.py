"""Выбор символа по яркости ячейки (принцип референса app.py)."""
from __future__ import annotations

import numpy as np

from .config import EngineConfig
from .glyphs import RAMP


def select_symbols(small: np.ndarray, black: np.ndarray, cfg: EngineConfig) -> np.ndarray:
    """Индекс символа RAMP для каждой ячейки, uint8 (rows, cols).

    gray = RGB2GRAY(small) / 255 (коэффициенты 0.299 / 0.587 / 0.114, как в OpenCV,
    с округлением до 8 бит), index = round(gray ** 0.72 * (len(RAMP) - 1)),
    затем ограничение диапазоном. Чёрные ячейки получают пробел (индекс 0).
    Форма символа в выборе не участвует.
    """
    rgb = small.astype(np.float32)
    gray = np.rint(rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114) / 255.0
    last = len(RAMP) - 1
    idx = np.clip(np.rint(np.power(gray, cfg.symbol_gamma) * last), 0, last).astype(np.uint8)
    idx[black] = 0
    return idx
