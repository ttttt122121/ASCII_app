"""Сквозная проверка: выбранный Standard/Detailed доходит до движка во всех GIF-сценариях.

Путь: POST /jobs (mode) -> SQLite -> Worker -> ConversionService.convert -> движок (convert_gif_to_mp4 /
convert_video(animation=True)). Три входа: обычный MP4 (вывод "GIF"), исходный GIF, Telegram-анимация (MP4 без звука).
Во всех сценариях результат - MP4 H.264 без звука не длиннее 5 секунд; длинные файлы проходят подтверждение обрезки,
и режим при этом не теряется. Режим никогда не подменяется Standard: в сервисе нет вызова convert_video(to_gif=True).

Запуск: python -m unittest tests.test_animation_mode_path -v   (нужны httpx, python-multipart, ffmpeg, ffprobe, шрифт)
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

import engine.service as service_mod
from api.main import create_app
from api.worker import Worker
from engine.config import EngineConfig
from engine.service import ConversionService
from tests.test_animation_job import make_mp4
from tests.test_api import FFMPEG, FFPROBE, make_gif
from tests.test_jobs import make_settings
from tests.test_service import FONT, probe, setUpModule, tearDownModule     # noqa: F401  (фикстуры шрифта)

MODES = ("standard", "detailed")


def cols_from(log: list[str]) -> int:
    for line in log:
        m = re.search(r"сетка (\d+)x", line)
        if m:
            return int(m.group(1))
    raise AssertionError("в логе нет строки сетки: " + "\n".join(log))


@unittest.skipIf(TestClient is None, "нужен httpx (pip install httpx)")
@unittest.skipUnless(FFMPEG and FFPROBE and FONT, "нужны ffmpeg, ffprobe и шрифт")
class AnimationModePathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Path(tempfile.mkdtemp(prefix="mode path src "))
        cls.addClassCleanup(shutil.rmtree, src, ignore_errors=True)
        cls.inputs = {                                   # имя -> (байты, animation-флаг POST /jobs, короткий ли)
            "mp4-short": (make_mp4(src / "a.mp4", 2, audio=True), True, True),
            "mp4-long": (make_mp4(src / "b.mp4", 8, audio=True), True, False),
            "gif-short": (make_gif(12, 100), False, True),
            "gif-long": (make_gif(3, 3000), False, False),                    # 9 с
            "telegram-short": (make_mp4(src / "c.mp4", 2, audio=False), True, True),
            "telegram-long": (make_mp4(src / "d.mp4", 8, audio=False), True, False),
        }

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="mode path "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        client = TestClient(create_app(make_settings(self.root), run_worker=False))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.client = client
        self.log: list[str] = []
        self.service = ConversionService(self.root / "jobs", EngineConfig(font_path=FONT, workers=2), self.log.append)
        self.worker = Worker(client.app.state.job_store, self.service, client.app.state.settings.upload_root,
                             poll_seconds=0.01)

    def upload(self, data: bytes) -> str:
        resp = self.client.post("/uploads", files={"file": ("f.bin", data, "application/octet-stream")})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()["upload_id"]

    def run_scenario(self, name: str, mode: str):
        """Полный путь API -> Worker -> движок. Возвращает (ответ POST /jobs, результат convert, колонки, шаги)."""
        data, animation, short = self.inputs[name]
        upload_id = self.upload(data)
        body = {"upload_id": upload_id, "mode": mode, "keep_audio": False}
        if animation:
            body["animation"] = True
        if not short:                                    # сначала отказ без согласия: задача не создаётся
            refused = self.client.post("/jobs", json=body)
            self.assertEqual(refused.status_code, 422, (name, mode))
            self.assertEqual(refused.json()["error"]["code"], "truncation_required")
            self.assertEqual(refused.json()["error"]["details"]["limit_seconds"], 5.0)
            body["confirm_truncate"] = True              # режим повторно передаётся вместе с согласием
        resp = self.client.post("/jobs", json=body)
        self.assertEqual(resp.status_code, 201, resp.text)
        job = resp.json()
        self.assertEqual((job["file_type"], job["mode"]), ("animation", mode), (name, mode))
        self.assertEqual(job["confirm_truncate"], not short)
        self.log.clear()
        real_convert, calls = self.service.convert, []

        def spy(path, mode_arg="standard", **kw):
            calls.append((mode_arg, kw))
            return real_convert(path, mode_arg, **kw)

        with mock.patch.object(self.service, "convert", spy):
            self.worker._process(self.client.app.state.job_store.claim_next())
        done = self.client.get(f"/jobs/{job['job_id']}").json()
        self.assertEqual(done["status"], "completed", (name, mode, done))
        self.assertEqual(done["mode"], mode)
        result = self.client.get(f"/jobs/{job['job_id']}/result")
        self.assertEqual((result.status_code, result.headers["content-type"]), (200, "video/mp4"))
        out = self.root / "result.mp4"
        out.write_bytes(result.content)
        return job, calls, cols_from(self.log), out

    def test_mode_reaches_engine_in_every_animation_scenario(self):
        for name, (_, animation, short) in self.inputs.items():
            cols = {}
            for mode in MODES:
                _, calls, cols[mode], out = self.run_scenario(name, mode)
                # Worker передал в движок именно выбранный режим (а не Standard) и нужные флаги
                self.assertEqual(len(calls), 1, (name, mode))
                self.assertEqual(calls[0][0], mode, (name, mode))
                self.assertEqual(calls[0][1].get("animation", False), animation, (name, mode))
                self.assertEqual(calls[0][1]["allow_truncation"], not short, (name, mode))
                # результат: H.264 без звука, не длиннее 5 секунд
                streams, seconds = probe(out)
                self.assertEqual(streams["video"]["codec_name"], "h264", (name, mode))
                self.assertNotIn("audio", streams, (name, mode))
                self.assertLessEqual(seconds, 5.1, (name, mode))
                if not short:
                    self.assertGreater(seconds, 4.5, (name, mode))            # обрезано до лимита, а не до нуля
            self.assertGreater(cols["detailed"], cols["standard"], (name, cols))   # Detailed действительно плотнее

    def test_engine_runs_the_requested_mode_and_never_forces_standard(self):
        for name in ("mp4-short", "gif-short", "telegram-short", "mp4-long", "gif-long"):
            data, animation, short = self.inputs[name]
            for mode in MODES:
                upload_id = self.upload(data)
                body = {"upload_id": upload_id, "mode": mode, "confirm_truncate": not short}
                if animation:
                    body["animation"] = True
                self.assertEqual(self.client.post("/jobs", json=body).status_code, 201)
                with mock.patch.object(service_mod, "convert_video", wraps=service_mod.convert_video) as cv, \
                        mock.patch.object(service_mod, "convert_gif_to_mp4",
                                          wraps=service_mod.convert_gif_to_mp4) as cg:
                    self.worker._process(self.client.app.state.job_store.claim_next())
                (spy,) = [s for s in (cv, cg) if s.call_count]
                self.assertEqual(spy.call_count, 1, (name, mode))
                cfg = spy.call_args.args[1]
                self.assertEqual(cfg.detail_mode, mode, (name, mode))          # режим в конфиге движка
                self.assertFalse(spy.call_args.kwargs.get("to_gif", False), (name, mode))   # настоящий GIF не используется
                if spy is cv:
                    self.assertTrue(spy.call_args.kwargs["animation"], (name, mode))

    def test_service_has_no_path_to_forced_standard(self):
        # единственное принудительное Standard в движке - convert_video(to_gif=True) (настоящий .gif, только консоль);
        # сервис, Worker и API его не вызывают
        for module in ("engine/service.py", "api/worker.py", "api/routes.py", "bot/handlers.py"):
            text = (Path(__file__).resolve().parent.parent / module).read_text(encoding="utf-8")
            self.assertNotIn("to_gif=True", text, module)
            self.assertNotIn("config_for_mode(STANDARD", text, module)

    def test_output_names_follow_the_chosen_mode(self):
        for name in ("gif-short", "mp4-short"):
            for mode, suffix in (("standard", "_ascii_anim.mp4"), ("detailed", "_ascii_detailed_anim.mp4")):
                job, *_ = self.run_scenario(name, mode)
                produced = [p.name for p in (self.root / "jobs" / job["job_id"]).iterdir()]
                self.assertTrue(any(p.endswith(suffix) for p in produced), (name, mode, produced))


if __name__ == "__main__":
    unittest.main()
