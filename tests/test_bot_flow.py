"""Тесты сценария Telegram-бота на заглушках (без Telegram и Backend): выбор способа вывода MP4, детализации, GIF.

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
        status.answer_video = AsyncMock()
        status.answer_animation = AsyncMock()
        status.answer_document = AsyncMock()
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

    async def pick_output(self, status, upload_id: str, choice: str, user: int = USER):
        query = self.query(status, f"out:{choice}:{upload_id}", user)
        await handlers.on_output_choice(query, self.pending)
        return query

    def complete_job(self, media_type: str = "video/mp4"):
        self.backend.get_job.return_value = {"status": "completed"}
        self.backend.download_result = AsyncMock(return_value=media_type)

    def keyboard(self, status) -> list[str]:
        return [b.callback_data for b in status.edit_text.call_args.kwargs["reply_markup"].inline_keyboard[0]]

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
        self.assertEqual(status.edit_text.call_args.args[0], handlers.texts.OUTPUT_QUESTION)    # сначала способ вывода
        await self.pick_output(status, UID_A, "v")
        self.assertEqual(status.edit_text.call_args.args[0], handlers.texts.MODE_QUESTION)
        await self.choose(status, UID_A, "d")
        call = self.job_call()
        self.assertEqual((call["mode"], call["confirm_truncate"], call["animation"]), ("detailed", False, False))

    # ---------------------------------------------------------------- выбор способа вывода MP4

    async def test_regular_mp4_asks_output_first_and_creates_no_job(self):
        status = await self.send(upload_info(UID_A, file_type="video", format="mp4", has_audio=True))
        self.backend.create_job.assert_not_called()
        self.assertEqual(status.edit_text.call_args.args[0], handlers.texts.OUTPUT_QUESTION)
        self.assertEqual(self.keyboard(status), [f"out:v:{UID_A}", f"out:g:{UID_A}"])
        self.assertTrue(self.guard.acquire(CHAT))
        self.guard.release(CHAT)

    async def test_video_output_keeps_audio_and_sends_video(self):
        self.complete_job()
        status = await self.send(upload_info(UID_A, file_type="video", format="mp4", has_audio=True))
        await self.pick_output(status, UID_A, "v")
        self.assertEqual(self.keyboard(status), [f"mode:s:{UID_A}", f"mode:d:{UID_A}"])
        self.backend.create_job.assert_not_called()                  # после способа вывода задачи ещё нет
        await self.choose(status, UID_A, "s")
        call = self.job_call()
        self.assertEqual((call["mode"], call["animation"], call["keep_audio"]), ("standard", False, True))
        status.answer_video.assert_awaited_once()
        status.answer_animation.assert_not_called()

    async def test_gif_output_uses_animation_rules_without_audio_and_sends_animation(self):
        self.complete_job()
        for choice, mode in (("s", "standard"), ("d", "detailed")):
            status = await self.send(upload_info(UID_A, file_type="video", format="mp4", has_audio=True))
            await self.pick_output(status, UID_A, "g")
            await self.choose(status, UID_A, choice)
            call = self.job_call()
            self.assertEqual((call["mode"], call["animation"], call["keep_audio"], call["confirm_truncate"]),
                             (mode, True, False, False))
            status.answer_animation.assert_awaited_once()
            status.answer_video.assert_not_called()

    async def test_gif_output_of_long_mp4_asks_truncation_then_sends_animation(self):
        self.complete_job()
        self.backend.create_job.side_effect = [
            BackendError("truncation_required", 422, {"limit_seconds": 5.0, "source_seconds": 20.0}),
            {"job_id": "j" * 32}]
        status = await self.send(upload_info(UID_A, file_type="video", format="mp4", duration_seconds=20.0))
        await self.pick_output(status, UID_A, "g")
        await self.choose(status, UID_A, "d")
        self.assertEqual(self.backend.create_job.await_count, 1)
        self.assertIn("5", status.edit_text.call_args.args[0])
        await self.confirm(status, UID_A, "y")
        call = self.job_call()
        self.assertEqual((call["mode"], call["confirm_truncate"], call["animation"], call["keep_audio"]),
                         ("detailed", True, True, False))
        status.answer_animation.assert_awaited_once()
        status.answer_video.assert_not_called()

    async def test_declined_truncation_for_gif_output_creates_no_job(self):
        self.backend.create_job.side_effect = BackendError("truncation_required", 422, {"limit_seconds": 5.0})
        status = await self.send(upload_info(UID_A, file_type="video", format="mp4"))
        await self.pick_output(status, UID_A, "g")
        await self.choose(status, UID_A, "s")
        await self.confirm(status, UID_A, "n")
        self.assertEqual(self.backend.create_job.await_count, 1)

    async def test_mode_cannot_be_chosen_before_output(self):
        status = await self.send(upload_info(UID_A, file_type="video", format="mp4"))
        query = await self.choose(status, UID_A, "s")
        self.backend.create_job.assert_not_called()
        self.assertTrue(query.answer.call_args.kwargs["show_alert"])
        await self.pick_output(status, UID_A, "v")                   # запись осталась: выбор вывода всё ещё работает
        await self.choose(status, UID_A, "s")
        self.assertEqual(self.backend.create_job.await_count, 1)

    async def test_output_double_click_and_foreign_user_and_expired(self):
        status = await self.send(upload_info(UID_A, file_type="video", format="mp4"))
        foreign = await self.pick_output(status, UID_A, "g", user=2)
        self.assertTrue(foreign.answer.call_args.kwargs["show_alert"])
        await self.pick_output(status, UID_A, "g")
        again = await self.pick_output(status, UID_A, "v")           # второе нажатие не меняет выбор
        self.assertTrue(again.answer.call_args.kwargs["show_alert"])
        await self.choose(status, UID_A, "s")
        self.assertTrue(self.job_call()["animation"])                # остался первый выбор: GIF
        stale = await self.pick_output(self.status_message(), "c" * 32, "v")
        self.assertTrue(stale.answer.call_args.kwargs["show_alert"])
        bad = self.query(status, f"out:x:{UID_A}")
        await handlers.on_output_choice(bad, self.pending)
        self.assertTrue(bad.answer.call_args.kwargs["show_alert"])

    async def test_two_mp4_uploads_keep_separate_outputs(self):
        first = await self.send(upload_info(UID_A, file_type="video", format="mp4"))
        second = await self.send(upload_info(UID_B, file_type="video", format="mp4"))
        await self.pick_output(second, UID_B, "g")
        await self.pick_output(first, UID_A, "v")
        await self.choose(second, UID_B, "s")
        await self.choose(first, UID_A, "s")
        flags = {c.args[0]: c.kwargs["animation"] for c in self.backend.create_job.call_args_list}
        self.assertEqual(flags, {UID_B: True, UID_A: False})

    async def test_busy_chat_keeps_output_choice_flow_available(self):
        status = await self.send(upload_info(UID_A, file_type="video", format="mp4"))
        await self.pick_output(status, UID_A, "g")
        self.assertTrue(self.guard.acquire(CHAT))                    # идёт другая обработка
        busy = await self.choose(status, UID_A, "s")
        self.assertTrue(busy.answer.call_args.kwargs["show_alert"])
        self.backend.create_job.assert_not_called()
        self.guard.release(CHAT)
        await self.choose(status, UID_A, "s")
        self.assertEqual(self.backend.create_job.await_count, 1)

    async def test_mp4_sent_as_document_also_asks_output(self):
        status = self.status_message()
        self.backend.upload.return_value = upload_info(UID_A, file_type="video", format="mp4", has_audio=True)
        message = self.incoming(status)
        message.document = MagicMock(file_id="f", file_size=1000, mime_type="video/mp4", file_name="clip.mp4")
        await handlers.on_document(message, self.bot, self.backend, self.pending, self.guard)
        self.assertEqual(status.edit_text.call_args.args[0], handlers.texts.OUTPUT_QUESTION)

    async def test_mp4_sent_as_video_also_asks_output(self):
        status = self.status_message()
        self.backend.upload.return_value = upload_info(UID_A, file_type="video", format="mp4", has_audio=True)
        message = self.incoming(status)
        message.video = MagicMock(file_id="f", file_size=1000)
        await handlers.on_video(message, self.bot, self.backend, self.pending, self.guard)
        self.assertEqual(status.edit_text.call_args.args[0], handlers.texts.OUTPUT_QUESTION)

    async def test_gif_and_photo_have_no_output_choice(self):
        cases = ((upload_info(UID_A, file_type="animation", format="gif", max_processing_seconds=5.0), False),
                 (upload_info(UID_A, file_type="video", format="mp4", has_audio=False), True),   # Telegram-анимация
                 (upload_info(UID_A), False))                                                        # фото
        for upload, animation in cases:
            status = await self.send(upload, animation=animation)
            self.assertEqual(status.edit_text.call_args.args[0], handlers.texts.MODE_QUESTION, upload)
            self.assertEqual(self.keyboard(status), [f"mode:s:{UID_A}", f"mode:d:{UID_A}"])

    async def test_gif_results_are_sent_as_animation(self):
        self.complete_job()
        cases = ((upload_info(UID_A, file_type="animation", format="gif", max_processing_seconds=5.0), False),
                 (upload_info(UID_B, file_type="video", format="mp4", has_audio=False), True))
        for upload, animation in cases:
            status = await self.send(upload, animation=animation)
            await self.choose(status, upload["upload_id"], "s")
            status.answer_animation.assert_awaited_once()
            status.answer_video.assert_not_called()
            self.assertTrue(self.job_call()["keep_audio"])           # прежний запрос Backend для GIF не менялся

    async def test_photo_result_is_still_sent_as_document(self):
        self.complete_job("image/png")
        status = await self.send(upload_info(UID_A))
        await self.choose(status, UID_A, "s")
        status.answer_document.assert_awaited_once()
        status.answer_animation.assert_not_called()
        status.answer_video.assert_not_called()

    # ---------------------------------------------------------------- режим во всех GIF-сценариях

    async def gif_scenario(self, name: str, mode_choice: str):
        """Три входа GIF-вывода: обычный MP4 -> «GIF», исходный GIF, Telegram-анимация. Возвращает (status, id)."""
        if name == "mp4":
            status = await self.send(upload_info(UID_A, file_type="video", format="mp4", has_audio=True))
            await self.pick_output(status, UID_A, "g")
        elif name == "gif":
            status = await self.send(upload_info(UID_A, file_type="animation", format="gif",
                                                 max_processing_seconds=5.0))
        else:
            status = await self.send(upload_info(UID_A, file_type="video", format="mp4", has_audio=False),
                                     animation=True)
        self.assertEqual(self.keyboard(status), [f"mode:s:{UID_A}", f"mode:d:{UID_A}"], name)   # выбор режима есть всегда
        return status

    async def test_every_gif_scenario_sends_chosen_mode_to_backend(self):
        self.complete_job()
        for name in ("mp4", "gif", "telegram"):
            for choice, mode in (("s", "standard"), ("d", "detailed")):
                status = await self.gif_scenario(name, choice)
                await self.choose(status, UID_A, choice)
                call = self.job_call()
                self.assertEqual(call["mode"], mode, (name, mode))
                self.assertFalse(call["confirm_truncate"])
                self.assertEqual(call["animation"], name != "gif", (name, mode))       # у настоящего GIF флага нет
                status.answer_animation.assert_awaited_once()
                status.answer_video.assert_not_called()

    async def test_mode_survives_truncation_confirmation_in_every_gif_scenario(self):
        self.complete_job()
        for name in ("mp4", "gif", "telegram"):
            for choice, mode in (("s", "standard"), ("d", "detailed")):
                self.backend.create_job.reset_mock()
                self.backend.create_job.side_effect = [
                    BackendError("truncation_required", 422, {"limit_seconds": 5.0, "source_seconds": 12.0}),
                    {"job_id": "j" * 32}]
                if name == "gif":                                    # настоящий GIF: длительность известна из upload
                    self.backend.create_job.side_effect = [{"job_id": "j" * 32}]     # проба не нужна
                    status = await self.send(upload_info(UID_A, file_type="animation", format="gif",
                                                         status="requires_confirmation", requires_confirmation=True,
                                                         max_processing_seconds=5.0))
                    await self.choose(status, UID_A, choice)
                    self.backend.create_job.assert_not_called()      # сначала вопрос об обрезке
                else:
                    status = await self.gif_scenario(name, choice)
                    await self.choose(status, UID_A, choice)
                    self.assertFalse(self.job_call()["confirm_truncate"])    # проба без согласия, режим уже выбран
                    self.assertEqual(self.job_call()["mode"], mode, (name, mode))
                self.assertIn("5", status.edit_text.call_args.args[0])        # вопрос об обрезке задан
                await self.confirm(status, UID_A, "y")
                call = self.job_call()
                self.assertEqual((call["mode"], call["confirm_truncate"]), (mode, True), (name, mode))
                self.assertEqual(call["animation"], name != "gif", (name, mode))
                status.answer_animation.assert_awaited_once()
                self.backend.create_job.side_effect = None

    async def test_declined_truncation_creates_no_job_in_both_modes(self):
        for choice in ("s", "d"):
            self.backend.create_job.reset_mock()
            self.backend.create_job.side_effect = BackendError("truncation_required", 422, {"limit_seconds": 5.0})
            status = await self.gif_scenario("telegram", choice)
            await self.choose(status, UID_A, choice)
            await self.confirm(status, UID_A, "n")
            self.assertEqual(self.backend.create_job.await_count, 1)       # только проба без согласия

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
