"""Запуск бота: python -m bot"""
from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.session.aiohttp import AiohttpSession
from aiohttp.resolver import ThreadedResolver

from .api_client import BackendClient
from .config import BotConfigError, BotSettings
from .handlers import router
from .state import ChatGuard, PendingConfirmations

logger = logging.getLogger("ascii_bot")


def build_bot_session() -> AiohttpSession:
    """HTTP-сессия Telegram с системным DNS-резолвером.

    aiohttp при установленном aiodns выбирает AsyncResolver, который на этой машине
    не может связаться с DNS-серверами (`aiodns.error.DNSError: Could not contact DNS
    servers`). ThreadedResolver использует системный getaddrinfo и работает так же, как
    обычный nslookup/Test-NetConnection. Резолвер задаётся до первого запроса: aiogram
    создаёт TCPConnector из `_connector_init` лениво, при первом обращении к Telegram.
    """
    session = AiohttpSession()
    session._connector_init["resolver"] = ThreadedResolver()
    return session


async def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        settings = BotSettings.from_env()
    except BotConfigError as err:
        print(f"Ошибка настройки: {err}", file=sys.stderr)
        return 1

    backend = BackendClient(settings.api_base_url)
    bot = Bot(token=settings.token, session=build_bot_session())
    dispatcher = Dispatcher(backend=backend, pending=PendingConfirmations(), guard=ChatGuard())
    dispatcher.include_router(router)
    try:
        if await backend.ping():
            logger.info("Backend доступен: %s", settings.api_base_url)
        else:
            logger.warning("Backend пока недоступен (%s): бот запущен, файлы будут обрабатываться, когда он появится",
                           settings.api_base_url)
        logger.info("Бот запущен")
        await dispatcher.start_polling(bot, allowed_updates=["message", "callback_query"])
    finally:
        await backend.close()
        await bot.session.close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        pass
