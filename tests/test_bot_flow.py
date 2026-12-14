"""Тесты сценария Telegram-бота на заглушках (без Telegram и Backend): выбор детализации, GIF, MP4-анимация.

Запуск: python -m unittest tests.test_bot_flow -v   (нужен aiogram)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from aiogram.types import CallbackQuery, Message
    from aiohttp.resolver import ThreadedResolver
    from bot import __main__ as bot_main
    from bot import handlers
    from bot.api_client import BackendError
    from bot.state import ChatGuard, PendingConfirmations
except ImportError:                      # aiogram не установлен
    handlers = None
    bot_main = None
    ThreadedResolver = None

UID_A, UID_B = "a" * 32, "b" * 32
USER, CHAT = 1, 100


def upload_info(upload_id: str, **kw) -> dict:
    info = {"upload_id": upload_id, "status": "ready", "file_type": "image", "format": "png",
            "requires_confirmation": False, "max_processing_seconds": None}
    info.update(kw)
    return info


@unittest.skipIf(handlers is None, "нужен aiogram (pip install aiogram)")
class BotFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pending, self.guard = PendingConfirmations(), ChatGuard()
        self.backend = MagicMock()
        self.backend.create_job = AsyncMock(return_value={"job_id": "j" * 32})
        self.backend.get_job = AsyncMock(return_value={"status": "failed", "error_code": "media_error"})
        self.backend.upload = AsyncMock()
        self.bot = MagicMock()
        self.bot.download = AsyncMock()
        patcher = mock.patch.object(handlers, "POLL_SECONDS", 0)
        patcher.start()
        self.addCleanup(patcher.stop)

    # ---------------------------------------------------------------- заглушки

    def status_message(self):
        status = MagicMock(spec=Message)
        status.chat = MagicMock(id=CHAT)
        status.edit_text = AsyncMock()
        status.answer = AsyncMock()
        return status

    def incoming(self, status):
        message = MagicMock(spec=Message)
        message.chat = MagicMock(id=CHAT)
        message.from_user = MagicMock(id=USER)
        message.answer = AsyncMock(return_value=status)
        return message

    def query(self, status, data: str, user: int = USER):
        query = MagicMock(spec=CallbackQuery)
        query.data = data
        query.from_user = MagicMock(id=user)
        query.message = status
        query.answer = AsyncMock()
        return query

    async def send(self, upload: dict, *, animation: bool = False, status=None):
        status = status or self.status_message()
        self.backend.upload.return_value = upload
        await handlers._intake(self.incoming(status), self.bot, self.backend, self.pending, self.guard,
                               "file", 1000, ".mp4", animation=animation)
        return status

    async def choose(self, status, upload_id: str, choice: str, user: int = USER):
        query = self.query(status, f"mode:{choice}:{upload_id}", user)
        await handlers.on_mode_choice(query, self.bot, self.backend, self.pending, self.guard)
        return query

    async def confirm(self, status, upload_id: str, answer: str, user: int = USER):
        query = self.query(status, f"gif:{answer}:{upload_id}", user)
        await handlers.on_gif_confirmation(query, self.bot, self.backend, self.pending, self.guard)
        return query

    def job_call(self, index: int = -1) -> dict:
        return self.backend.create_job.call_args_list[index].kwargs

    # ---------------------------------------------------------------- выбор детализации

    async def test_no_job_until_mode_is_chosen(self):
        status = await self.send(upload_info(UID_A))
        self.backend.create_job.assert_not_called()
        markup = status.edit_text.call_args.kwargs["reply_markup"]
        self.assertEqual([b.callback_data for b in markup.inline_keyboard[0]], [f"mode:s:{UID_A}", f"mode:d:{UID_A}"])
        self.assertTrue(self.guard.acquire(CHAT))                    # чат после загрузки свободен
        self.guard.release(CHAT)

    async def test_chosen_mode_is_sent_to_backend(self):
        for choice, mode in (("s", "standard"), ("d", "detailed")):
            status = await self.send(upload_info(UID_A))
            await self.choose(status, UID_A, choice)
            self.assertEqual(self.job_call()["mode"], mode)
            self.assertFalse(self.job_call()["confirm_truncate"])
            self.assertFalse(self.job_call()["animation"])

    async def test_choice_is_not_remembered_between_uploads(self):
        status = await self.send(upload_info(UID_A))
        await self.choose(status, UID_A, "d")
        self.backend.create_job.reset_mock()
        status = await self.send(upload_info(UID_B))
        self.backend.create_job.assert_not_called()                  # новый файл - снова вопрос, не прежний режим
        self.assertIn("mode:", status.edit_text.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data)

    async def test_two_pending_uploads_do_not_mix(self):
        first, second = await self.send(upload_info(UID_A)), await self.send(upload_info(UID_B))
        await self.choose(second, UID_B, "d")
        await self.choose(first, UID_A, "s")
        modes = {c.args[0]: c.kwargs["mode"] for c in self.backend.create_job.call_args_list}
        self.assertEqual(modes, {UID_B: "detailed", UID_A: "standard"})

    async def test_double_click_creates_one_job(self):
        status = await self.send(upload_info(UID_A))
        await self.choose(status, UID_A, "d")
        again = await self.choose(status, UID_A, "s")
        self.assertEqual(self.backend.create_job.await_count, 1)
        self.assertTrue(again.answer.call_args.kwargs["show_alert"])

    async def test_foreign_user_cannot_choose(self):
        status = await self.send(upload_info(UID_A))
        await self.choose(status, UID_A, "d", user=2)
        self.backend.create_job.assert_not_called()
        await self.choose(status, UID_A, "d")                        # владелец по-прежнему может
        self.assertEqual(self.job_call()["mode"], "detailed")

    async def test_busy_chat_keeps_the_choice_available(self):
        status = await self.send(upload_info(UID_A))
        self.assertTrue(self.guard.acquire(CHAT))                    # идёт другая обработка
        busy = await self.choose(status, UID_A, "s")
        self.backend.create_job.assert_not_called()
        self.assertTrue(busy.answer.call_args.kwargs["show_alert"])
        self.guard.release(CHAT)
        await self.choose(status, UID_A, "s")
        self.assertEqual(self.backend.create_job.await_count, 1)

    async def test_new_file_during_processing_is_busy(self):
        self.guard.acquire(CHAT)
        status = self.status_message()
        message = self.incoming(status)
        await handlers._intake(message, self.bot, self.backend, self.pending, self.guard, "f", 10, ".jpg")
        message.answer.assert_awaited_once_with(handlers.texts.BUSY)
        self.backend.upload.assert_not_called()

    async def test_expired_request(self):
        status = self.status_message()
        query = await self.choose(status, UID_A, "s")                # такой загрузки нет
        self.backend.create_job.assert_not_called()
        self.assertTrue(query.answer.call_args.kwargs["show_alert"])

    # ---------------------------------------------------------------- GIF и MP4-анимация

    async def test_long_gif_asks_truncation_after_mode(self):
        upload = upload_info(UID_A, file_type="animation", format="gif", requires_confirmation=True,
                             max_processing_seconds=5.0)
        status = await self.send(upload)
        self.backend.create_job.assert_not_called()
        await self.choose(status, UID_A, "d")
        self.backend.create_job.assert_not_called()                  # сначала согласие на обрезку
        markup = status.edit_text.call_args.kwargs["reply_markup"]
        self.assertEqual([b.callback_data for b in markup.inline_keyboard[0]], [f"gif:y:{UID_A}", f"gif:n:{UID_A}"])
        await self.confirm(status, UID_A, "y")
        call = self.job_call()
        self.assertEqual((call["mode"], call["confirm_truncate"], call["animation"]), ("detailed", True, False))

    async def test_declined_truncation_creates_no_job(self):
        upload = upload_info(UID_A, file_type="animation", format="gif", requires_confirmation=True,
                             max_processing_seconds=5.0)
        status = await self.send(upload)
        await self.choose(status, UID_A, "s")
        await self.confirm(status, UID_A, "n")
        self.backend.create_job.assert_not_called()
        await self.confirm(status, UID_A, "y")                       # после отказа запрос устарел
        self.backend.create_job.assert_not_called()

    async def test_confirmation_before_mode_is_rejected(self):
        upload = upload_info(UID_A, file_type="animation", format="gif", requires_confirmation=True,
                             max_processing_seconds=5.0)
        status = await self.send(upload)
        await self.confirm(status, UID_A, "y")
        self.backend.create_job.assert_not_called()

    async def test_short_gif_runs_right_after_mode(self):
        status = await self.send(upload_info(UID_A, file_type="animation", format="gif",
                                             max_processing_seconds=5.0))
        self.assertEqual(status.edit_text.call_args.args[0], handlers.texts.MODE_QUESTION)   # без оговорки про Standard
        self.assertNotIn("всегда", status.edit_text.call_args.args[0])
        await self.choose(status, UID_A, "d")
        call = self.job_call()
        self.assertEqual((call["mode"], call["confirm_truncate"], call["animation"]), ("detailed", False, False))

    async def test_telegram_animation_as_mp4_gets_animation_flag(self):
        status = await self.send(upload_info(UID_A, file_type="video", format="mp4", has_audio=False),
                                 animation=True)
        await self.choose(status, UID_A, "s")
        self.assertTrue(self.job_call()["animation"])

    async def test_long_telegram_animation_asks_truncation_on_backend_demand(self):
        self.backend.create_job.side_effect = [
            BackendError("truncation_required", 422, {"limit_seconds": 5.0, "source_seconds": 12.0}),
            {"job_id": "j" * 32}]
        status = await self.send(upload_info(UID_A, file_type="video", format="mp4"), animation=True)
        await self.choose(status, UID_A, "d")
        self.assertEqual(self.backend.create_job.await_count, 1)     # попытка без согласия: задача не создана
        self.assertFalse(self.job_call()["confirm_truncate"])
        self.assertIn("5", status.edit_text.call_args.args[0])
        await self.confirm(status, UID_A, "y")
        call = self.job_call()
        self.assertEqual((call["mode"], call["confirm_truncate"], call["animation"]), ("detailed", True, True))

    async def test_regular_video_is_not_treated_as_animation(self):
        status = await self.send(upload_info(UID_A, file_type="video", format="mp4", duration_seconds=25.0,
                                             has_audio=True))
        self.assertEqual(status.edit_text.call_args.args[0], handlers.texts.MODE_QUESTION)
        await self.choose(status, UID_A, "d")
        call = self.job_call()
        self.assertEqual((call["mode"], call["confirm_truncate"], call["animation"]), ("detailed", False, False))

    async def test_animation_flag_ignored_when_backend_sees_real_gif(self):
        status = await self.send(upload_info(UID_A, file_type="animation", format="gif"), animation=True)
        await self.choose(status, UID_A, "s")
        self.assertFalse(self.job_call()["animation"])               # настоящий GIF Backend обрабатывает сам


@unittest.skipIf(handlers is None, "нужен aiogram (pip install aiogram)")
class BotSessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_telegram_http_session_uses_threaded_resolver(self):
        """aiodns на этой машине не видит DNS-серверы. Бот обязан брать системный резолвер."""
        session = bot_main.build_bot_session()
        try:
            client = await session.create_session()
            self.assertIsInstance(client.connector._resolver, ThreadedResolver)
        finally:
            await session.close()


if __name__ == "__main__":
    unittest.main()
