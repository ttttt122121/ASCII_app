"""Ограничение числа одновременных загрузок, скачиваний и фоновых проверок файлов.

Слот занимается без ожидания (try_acquire): лишний запрос сразу получает 429, event loop не блокируется.
Счётчик меняется только в потоке event loop без await между проверкой и увеличением, поэтому он атомарен.
Слот освобождается ровно один раз (release идемпотентен) - в finally обработчика или после отправки ответа.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, TypeVar

logger = logging.getLogger("ascii_api")

T = TypeVar("T")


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


class InspectionRunner:
    """Ограниченный запуск проверок файлов в потоках.

    Отмена ожидающего запроса не отменяет уже запущенный поток и не освобождает разрешение до его
    фактического завершения. Поэтому отменённые запросы не накапливают неограниченное число фоновых
    проверок, а вызывающий код может безопасно удалять .partial только после возврата из run().
    """

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("limit должен быть не меньше 1")
        self.limit = limit
        self._slots = asyncio.Semaphore(limit)
        self._tasks: set[asyncio.Task[Any]] = set()
        self._pending = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._closed = False

    @property
    def active(self) -> int:
        """Сколько проверок сейчас выполняется (ожидающие разрешение не считаются)."""
        return len(self._tasks)

    async def run(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Выполняет func в потоке, удерживая разрешение до завершения потока.

        При отмене внешней задачи ожидает завершения потока и только затем пробрасывает CancelledError.
        """
        if self._closed:
            raise RuntimeError("Проверки файлов уже остановлены.")
        self._pending += 1
        self._idle.clear()
        try:
            await self._slots.acquire()
            try:
                if self._closed:                   # stop() мог начаться, пока задача ждала семафор
                    raise RuntimeError("Проверки файлов уже остановлены.")
                task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
                try:
                    return await asyncio.shield(task)
                except asyncio.CancelledError:
                    await self._wait(task)
                    raise
            finally:
                self._slots.release()
        finally:
            self._pending -= 1
            if self._pending == 0:
                self._idle.set()

    @staticmethod
    async def _wait(task: asyncio.Task[Any]) -> None:
        """Дожидается потока, даже если внешнюю задачу отменяют повторно."""
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except BaseException:
                return

    async def stop(self) -> None:
        """Запрещает новые проверки и дожидается уже запущенных и ожидающих разрешение."""
        self._closed = True
        await self._idle.wait()
