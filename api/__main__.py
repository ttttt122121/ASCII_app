"""Запуск Backend: `python -m api`.

Слушает только локальный адрес (127.0.0.1:8000), чтобы API без авторизации не оказался случайно открыт в сеть.
Адрес и порт: ASCII_API_HOST / ASCII_API_PORT; не локальный адрес требует ASCII_API_ALLOW_PUBLIC_HOST=1.
Прежний запуск `uvicorn api.main:app` работает как раньше (uvicorn без --host тоже слушает 127.0.0.1).
"""
from __future__ import annotations

import sys

from .config import SettingsError, bind_address


def main() -> int:
    try:
        host, port = bind_address()
    except SettingsError as exc:
        print(f"Ошибка настройки: {exc}", file=sys.stderr)
        return 2
    import uvicorn
    uvicorn.run("api.main:app", host=host, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
