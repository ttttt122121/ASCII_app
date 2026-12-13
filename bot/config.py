"""Настройки бота из переменных окружения и файла .env.

TELEGRAM_BOT_TOKEN   - токен бота от @BotFather (обязательно; в коде и в логах не хранится).
ASCII_API_BASE_URL   - адрес Backend (по умолчанию http://127.0.0.1:8000).

Файл .env ищется в корне проекта и в текущей директории; уже заданные переменные окружения приоритетнее.
Разбор .env минимальный (KEY=VALUE, комментарии "#", значения в кавычках), чтобы не добавлять зависимость.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


class BotConfigError(ValueError):
    """Недопустимая или отсутствующая настройка; сообщение называет переменную."""


def read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key:
            values[key] = value
    return values


@dataclass(frozen=True)
class BotSettings:
    token: str
    api_base_url: str = DEFAULT_API_BASE_URL

    def __repr__(self) -> str:                     # токен не попадает в логи и traceback
        return f"BotSettings(token=<hidden>, api_base_url={self.api_base_url!r})"

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None, dotenv_paths: list[Path] | None = None) -> "BotSettings":
        env: dict[str, str] = {}
        for path in dotenv_paths if dotenv_paths is not None else [PROJECT_ROOT / ".env", Path.cwd() / ".env"]:
            env.update(read_dotenv(path))
        env.update(os.environ if environ is None else environ)

        token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            raise BotConfigError("Не задан TELEGRAM_BOT_TOKEN: укажите токен бота в файле .env или в переменной окружения.")
        base_url = env.get("ASCII_API_BASE_URL", "").strip().rstrip("/") or DEFAULT_API_BASE_URL
        if not base_url.startswith(("http://", "https://")):
            raise BotConfigError("ASCII_API_BASE_URL: адрес должен начинаться с http:// или https://.")
        return cls(token=token, api_base_url=base_url)
