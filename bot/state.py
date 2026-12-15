"""Оперативное состояние бота в памяти процесса (после перезапуска не сохраняется; баз данных нет)."""
from __future__ import annotations

import time
from dataclasses import dataclass

CONFIRM_TTL_SECONDS = 15 * 60


@dataclass(frozen=True)
class Pending:
    """Загрузка, которая ждёт ответа пользователя. Всё, что выбрано для этой загрузки, хранится здесь:
    несколько файлов подряд не смешиваются, потому что ключ - upload_id."""
    user_id: int
    created: float
    animation: bool = False            # файл пришёл как Telegram-анимация (GIF в виде MP4)
    needs_truncate: bool = False       # GIF длиннее лимита: после выбора режима нужно согласие на обрезку
    mode: str | None = None            # None - режим ещё не выбран; иначе "standard" или "detailed"
    truncate_seconds: float | None = None   # сколько секунд будет обработано (известно перед вопросом об обрезке)
    awaiting_output: bool = False      # обычный MP4: сначала нужен выбор способа вывода (видео или GIF)
    output: str | None = None          # выбранный способ вывода MP4: "video" или "gif"; None - выбора не было
    send_animation: bool = False       # результат отправлять как Telegram Animation (GIF-сценарии и вывод "gif")


class PendingConfirmations:
    """Загрузки, ожидающие ответа пользователя: сначала (для обычного MP4) способ вывода, затем режим, затем (для длинных GIF) согласие на обрезку."""

    def __init__(self) -> None:
        self._items: dict[str, Pending] = {}

    def add(self, upload_id: str, user_id: int, *, animation: bool = False, needs_truncate: bool = False,
            mode: str | None = None, truncate_seconds: float | None = None, awaiting_output: bool = False,
            output: str | None = None, send_animation: bool = False) -> None:
        now = time.monotonic()
        self._items = {k: v for k, v in self._items.items() if now - v.created < CONFIRM_TTL_SECONDS}
        self._items[upload_id] = Pending(user_id, now, animation, needs_truncate, mode, truncate_seconds,
                                         awaiting_output, output, send_animation)

    def peek(self, upload_id: str, user_id: int) -> Pending | None:
        """Запись, если вопрос задавался именно этому пользователю и не устарел; иначе None. Запись не удаляется."""
        item = self._items.get(upload_id)
        if item is None or item.user_id != user_id or time.monotonic() - item.created >= CONFIRM_TTL_SECONDS:
            return None
        return item

    def take(self, upload_id: str, user_id: int) -> Pending | None:
        """peek и удаление записи: запись получает только один вызывающий (повторное нажатие даёт None)."""
        item = self.peek(upload_id, user_id)
        if item is not None:
            del self._items[upload_id]
        return item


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
