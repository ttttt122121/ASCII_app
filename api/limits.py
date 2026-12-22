"""Ограничение числа одновременных загрузок и скачиваний.

Слот занимается без ожидания (try_acquire): лишний запрос сразу получает 429, event loop не блокируется.
Счётчик меняется только в потоке event loop без await между проверкой и увеличением, поэтому он атомарен.
Слот освобождается ровно один раз (release идемпотентен) - в finally обработчика или после отправки ответа.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("ascii_api")


class Slot:
    def __init__(self, limiter: "ConcurrencyLimit") -> None:
        self._limiter: ConcurrencyLimit | None = limiter

    def release(self) -> None:
        limiter, self._limiter = self._limiter, None
        if limiter is not None:
            limiter._release()

    def __enter__(self) -> "Slot":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class ConcurrencyLimit:
    def __init__(self, limit: int, name: str = "") -> None:
        if limit < 1:
            raise ValueError("limit должен быть не меньше 1")
        self.limit = limit
        self.name = name
        self._active = 0

    @property
    def active(self) -> int:
        return self._active

    def try_acquire(self) -> Slot | None:
        """Свободный слот или None, если все заняты. Вызывать только из потока event loop."""
        if self._active >= self.limit:
            return None
        self._active += 1
        return Slot(self)

    def _release(self) -> None:
        if self._active > 0:
            self._active -= 1
        else:                                              # не должно происходить: счётчик не уходит в минус
            logger.error("Ограничитель %s: освобождение без занятого слота", self.name)


class Limits:
    def __init__(self, max_uploads: int, max_downloads: int) -> None:
        self.uploads = ConcurrencyLimit(max_uploads, "uploads")
        self.downloads = ConcurrencyLimit(max_downloads, "downloads")
