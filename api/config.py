"""Настройки Backend из переменных окружения.

ASCII_API_OUTPUT_ROOT  - корень выходных директорий задач (по умолчанию <проект>/output/jobs;
                         относительный путь отсчитывается от текущей директории запуска).
ASCII_API_UPLOAD_ROOT  - корень загруженных исходных файлов (по умолчанию <проект>/output/uploads).
                         Должен быть отдельной директорией: не совпадать с корнем задач и не лежать внутри него (и наоборот).
ASCII_API_DATABASE_PATH - файл SQLite с задачами (по умолчанию <проект>/output/ascii_app.sqlite3);
                         родительская директория создаётся при запуске, относительный путь отсчитывается
                         от текущей директории запуска.
ASCII_API_JOB_TIMEOUT_SECONDS - максимальный срок конвертации одной задачи в секундах (по умолчанию 900):
                         число больше 0 и не больше 86400. Время ожидания в очереди не входит.
ASCII_API_LOG_LEVEL    - уровень логирования: DEBUG, INFO, WARNING, ERROR (по умолчанию INFO);
                         при другом значении приложение не стартует и сообщает, какая переменная неверна.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

from engine.config import PROJECT_ROOT

ENV_PREFIX = "ASCII_API_"
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
MAX_JOB_TIMEOUT_SECONDS = 86400.0


class SettingsError(ValueError):
    """Недопустимое значение переменной окружения; сообщение называет переменную и допустимые значения."""


def _overlaps(a: Path, b: Path) -> bool:
    a, b = a.resolve(), b.resolve()
    return a == b or a in b.parents or b in a.parents


@dataclass(frozen=True)
class Settings:
    output_root: Path = PROJECT_ROOT / "output" / "jobs"
    upload_root: Path = PROJECT_ROOT / "output" / "uploads"
    database_path: Path = PROJECT_ROOT / "output" / "ascii_app.sqlite3"
    log_level: str = "INFO"
    job_timeout_seconds: float = 900.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.job_timeout_seconds) and 0 < self.job_timeout_seconds <= MAX_JOB_TIMEOUT_SECONDS):
            raise SettingsError(f"{ENV_PREFIX}JOB_TIMEOUT_SECONDS: допустимо число больше 0 и не больше "
                                f"{MAX_JOB_TIMEOUT_SECONDS:g}, получено {self.job_timeout_seconds!r}.")
        if _overlaps(self.output_root, self.upload_root):
            raise SettingsError(f"{ENV_PREFIX}UPLOAD_ROOT и {ENV_PREFIX}OUTPUT_ROOT должны быть разными директориями "
                                "и не вкладываться друг в друга: загрузки хранятся отдельно от результатов.")

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "Settings":
        env = os.environ if environ is None else environ
        defaults = cls()
        raw_level = env.get(f"{ENV_PREFIX}LOG_LEVEL", "").strip()
        level = raw_level.upper() if raw_level else defaults.log_level
        if level not in LOG_LEVELS:
            raise SettingsError(f"{ENV_PREFIX}LOG_LEVEL: допустимо {', '.join(LOG_LEVELS)}, получено {raw_level!r}.")

        def path_setting(name: str, default: Path) -> Path:
            raw = env.get(f"{ENV_PREFIX}{name}", "").strip()
            return Path(raw).expanduser().resolve() if raw else default

        raw_timeout = env.get(f"{ENV_PREFIX}JOB_TIMEOUT_SECONDS", "").strip()
        try:
            job_timeout = float(raw_timeout) if raw_timeout else defaults.job_timeout_seconds
        except ValueError:
            raise SettingsError(f"{ENV_PREFIX}JOB_TIMEOUT_SECONDS: нужно число секунд, получено {raw_timeout!r}.")

        return cls(output_root=path_setting("OUTPUT_ROOT", defaults.output_root),
                   upload_root=path_setting("UPLOAD_ROOT", defaults.upload_root),
                   database_path=path_setting("DATABASE_PATH", defaults.database_path), log_level=level,
                   job_timeout_seconds=job_timeout)

    @property
    def logging_level(self) -> int:
        return getattr(logging, self.log_level)
