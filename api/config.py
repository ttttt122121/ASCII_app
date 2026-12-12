"""Настройки Backend из переменных окружения.

ASCII_API_OUTPUT_ROOT  - корень выходных директорий задач (по умолчанию <проект>/output/jobs;
                         относительный путь отсчитывается от текущей директории запуска).
ASCII_API_LOG_LEVEL    - уровень логирования: DEBUG, INFO, WARNING, ERROR (по умолчанию INFO);
                         при другом значении приложение не стартует и сообщает, какая переменная неверна.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from engine.config import PROJECT_ROOT

ENV_PREFIX = "ASCII_API_"
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


class SettingsError(ValueError):
    """Недопустимое значение переменной окружения; сообщение называет переменную и допустимые значения."""


@dataclass(frozen=True)
class Settings:
    output_root: Path = PROJECT_ROOT / "output" / "jobs"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "Settings":
        env = os.environ if environ is None else environ
        defaults = cls()
        raw_level = env.get(f"{ENV_PREFIX}LOG_LEVEL", "").strip()
        level = raw_level.upper() if raw_level else defaults.log_level
        if level not in LOG_LEVELS:
            raise SettingsError(f"{ENV_PREFIX}LOG_LEVEL: допустимо {', '.join(LOG_LEVELS)}, получено {raw_level!r}.")
        root = env.get(f"{ENV_PREFIX}OUTPUT_ROOT", "").strip()
        return cls(output_root=Path(root).expanduser().resolve() if root else defaults.output_root, log_level=level)

    @property
    def logging_level(self) -> int:
        return getattr(logging, self.log_level)
