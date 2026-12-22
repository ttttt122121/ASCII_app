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

Хранение файлов (автоматическая очистка работает только в корнях задач и загрузок, корень output/ не трогает):
ASCII_API_UPLOAD_TTL_SECONDS    - сколько секунд живёт загрузка, для которой не создана ни одна задача (по умолчанию 900).
ASCII_API_SOURCE_TTL_SECONDS    - сколько секунд живёт исходник после завершения всех его задач (по умолчанию 900).
ASCII_API_RESULT_TTL_SECONDS    - сколько секунд живёт успешный результат после завершения задачи (по умолчанию 900).
ASCII_API_PARTIAL_MAX_AGE_SECONDS - возраст в секундах, после которого брошенные .partial и временные файлы
                         удаляются (по умолчанию 900). Файлы неудачных задач удаляются сразу после остановки процессов.
ASCII_API_CLEANUP_INTERVAL_SECONDS - пауза между проходами очистки (по умолчанию 60).
Все пять значений: число больше 0, не больше 604800 (интервал очистки - не больше 86400).

Защита диска (0 отключает проверку; при нарушении новые загрузки и задачи получают 507 insufficient_storage,
существующие файлы ради места не удаляются):
ASCII_API_MIN_FREE_DISK_MB      - минимум свободного места на диске в мегабайтах (по умолчанию 1024).
ASCII_API_MAX_STORAGE_MB        - максимум суммарного размера управляемых файлов (загрузки и результаты) в мегабайтах
                         (по умолчанию 2048).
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
MAX_TTL_SECONDS = 7 * 86400.0

# Числовые настройки: поле -> (единица для сообщений, допустим ли 0, максимум). Имя переменной - ASCII_API_<ПОЛЕ>.
_NUMERIC: dict[str, tuple[str, bool, float]] = {
    "job_timeout_seconds": ("секунд", False, MAX_JOB_TIMEOUT_SECONDS),
    "upload_ttl_seconds": ("секунд", False, MAX_TTL_SECONDS),
    "source_ttl_seconds": ("секунд", False, MAX_TTL_SECONDS),
    "result_ttl_seconds": ("секунд", False, MAX_TTL_SECONDS),
    "partial_max_age_seconds": ("секунд", False, MAX_TTL_SECONDS),
    "cleanup_interval_seconds": ("секунд", False, 86400.0),
    "min_free_disk_mb": ("мегабайт", True, 1e7),
    "max_storage_mb": ("мегабайт", True, 1e7),
}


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
    upload_ttl_seconds: float = 900.0
    source_ttl_seconds: float = 900.0
    result_ttl_seconds: float = 900.0
    partial_max_age_seconds: float = 900.0
    cleanup_interval_seconds: float = 60.0
    min_free_disk_mb: float = 1024.0
    max_storage_mb: float = 2048.0

    def __post_init__(self) -> None:
        for name, (_, allow_zero, maximum) in _NUMERIC.items():
            value = getattr(self, name)
            if not (math.isfinite(value) and (0 <= value if allow_zero else 0 < value) and value <= maximum):
                bound = f"число от 0 до {maximum:g}" if allow_zero else f"число больше 0 и не больше {maximum:g}"
                raise SettingsError(f"{ENV_PREFIX}{name.upper()}: допустимо {bound}, получено {value!r}.")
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

        numbers: dict[str, float] = {}
        for name, (unit, _, _) in _NUMERIC.items():
            raw = env.get(f"{ENV_PREFIX}{name.upper()}", "").strip()
            if not raw:
                continue
            try:
                numbers[name] = float(raw)
            except ValueError:
                raise SettingsError(f"{ENV_PREFIX}{name.upper()}: нужно число {unit}, получено {raw!r}.") from None

        return cls(output_root=path_setting("OUTPUT_ROOT", defaults.output_root),
                   upload_root=path_setting("UPLOAD_ROOT", defaults.upload_root),
                   database_path=path_setting("DATABASE_PATH", defaults.database_path), log_level=level, **numbers)

    @property
    def logging_level(self) -> int:
        return getattr(logging, self.log_level)
