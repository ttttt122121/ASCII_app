"""Оперативное состояние бота в памяти процесса (после перезапуска не сохраняется; баз данных нет)."""
from __future__ import annotations

import time
from dataclasses import dataclass

CONFIRM_TTL_SECONDS = 15 * 60


@dataclass(frozen=True)
class _Pending:
    user_id: int
    created: float


class PendingConfirmations:
    """Загрузки GIF, ожидающие ответа пользователя на вопрос об обрезке до 5 секунд."""

    def __init__(self) -> None:
        self._items: dict[str, _Pending] = {}

    def add(self, upload_id: str, user_id: int) -> None:
        now = time.monotonic()
        self._items = {k: v for k, v in self._items.items() if now - v.created < CONFIRM_TTL_SECONDS}
        self._items[upload_id] = _Pending(user_id, now)

    def peek(self, upload_id: str, user_id: int) -> bool:
        """True, если вопрос задавался именно этому пользователю и не устарел. Запись не удаляется."""
        item = self._items.get(upload_id)
        return item is not None and item.user_id == user_id and time.monotonic() - item.created < CONFIRM_TTL_SECONDS

    def take(self, upload_id: str, user_id: int) -> bool:
        """peek и удаление записи: True получает только один вызывающий (повторное нажатие даёт False)."""
        if not self.peek(upload_id, user_id):
            return False
        del self._items[upload_id]
        return True


class ChatGuard:
    """Не больше одной активной обработки на чат: защита от наплыва файлов от одного пользователя."""

    def __init__(self) -> None:
        self._active: set[int] = set()

    def acquire(self, chat_id: int) -> bool:
        if chat_id in self._active:
            return False
        self._active.add(chat_id)
        return True

    def release(self, chat_id: int) -> None:
        self._active.discard(chat_id)
