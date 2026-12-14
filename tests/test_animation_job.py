"""Тесты MP4-анимации (GIF из Telegram приходит как MP4): флаг animation в POST /jobs, Worker и ConversionService.

Запуск: python -m unittest tests.test_animation_job -v
Нужны httpx, python-multipart, ffmpeg и ffprobe; для ConversionService ещё шрифт (как в tests.test_service).
Обычное видео без флага animation должно вести себя как раньше: до 30 с, звук, детализированный режим.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

from api.jobs import JobStore
from api.main import create_app
from api.worker import Worker
from engine.config import EngineConfig
from engine.service import ConversionError, ConversionService, InputKind
from tests.test_api import FFMPEG, FFPROBE, encode, ff, make_gif, noise
from tests.test_jobs import make_settings
from tests.test_service import FONT, probe, setUpModule, tearDownModule     # noqa: F401  (фикстуры модуля шрифта)

NEED_FF = unittest.skipUnless(FFMPEG and FFPROBE, "нужны ffmpeg и ffprobe")


def make_mp4(path: Path, seconds: int, *, audio: bool) -> bytes:
    args = ["-f", "lavfi", "-i", f"testsrc2=size=128x96:rate=10:duration={seconds}"]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    args += ["-c:v", "libx264", "-pix_fmt", "yuv420p"] + (["-c:a", "aac"] if audio else []) + [str(path)]
    ff(*args)
    return path.read_bytes()


@unittest.skipIf(TestClient is None, "нужен httpx (pip install httpx)")
@NEED_FF
class AnimationJobApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = Path(tempfile.mkdtemp(prefix="anim src "))
        cls.short = make_mp4(cls.src / "short.mp4", 2, audio=True)
        cls.long = make_mp4(cls.src / "long.mp4", 8, audio=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.src, ignore_errors=True)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="anim root "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        client = TestClient(create_app(make_settings(self.root), run_worker=False))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.client = client

    def upload(self, data: bytes) -> str:
        resp = self.client.post("/uploads", files={"file": ("f.bin", data, "application/octet-stream")})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()["upload_id"]

    def post_job(self, upload_id: str, **body):
        return self.client.post("/jobs", json={"upload_id": upload_id, **body})

    def test_short_mp4_as_animation(self):
        upload_id = self.upload(self.short)
        for mode in ("standard", "detailed"):
            resp = self.post_job(upload_id, animation=True, mode=mode)
            self.assertEqual(resp.status_code, 201, resp.text)
            body = resp.json()
            self.assertEqual((body["file_type"], body["format"], body["mode"], body["keep_audio"],
                              body["confirm_truncate"]), ("animation", "mp4", mode, None, False))

    def test_long_mp4_animation_requires_confirmation(self):
        upload_id = self.upload(self.long)
        resp = self.post_job(upload_id, animation=True)
        self.assertEqual(resp.status_code, 422, resp.text)
        error = resp.json()["error"]
        self.assertEqual(error["code"], "truncation_required")
        self.assertEqual(error["details"]["limit_seconds"], 5.0)
        self.assertEqual(self.post_job(upload_id, animation=True, confirm_truncate=False).status_code, 422)
        body = self.post_job(upload_id, animation=True, confirm_truncate=True).json()
        self.assertEqual((body["file_type"], body["confirm_truncate"]), ("animation", True))

    def test_regular_mp4_is_unchanged_without_animation_flag(self):
        upload_id = self.upload(self.long)                         # 8 с: для обычного видео подтверждение не нужно
        body = self.post_job(upload_id, mode="detailed", keep_audio=False).json()
        self.assertEqual((body["file_type"], body["mode"], body["keep_audio"], body["confirm_truncate"]),
                         ("video", "detailed", False, False))
        self.assertEqual(self.post_job(upload_id, animation=False).json()["file_type"], "video")

    def test_animation_flag_ignored_for_non_mp4(self):
        png = self.post_job(self.upload(encode(noise(), "PNG")), animation=True, mode="detailed").json()
        self.assertEqual((png["file_type"], png["mode"]), ("image", "detailed"))
        gif = self.post_job(self.upload(make_gif(4, 100)), animation=True).json()
        self.assertEqual((gif["file_type"], gif["format"], gif["confirm_truncate"]), ("animation", "gif", False))
        long_gif = self.upload(make_gif(3, 3000))                  # настоящий длинный GIF: правила прежние
        self.assertEqual(self.post_job(long_gif, animation=True).status_code, 422)
        self.assertEqual(self.post_job(long_gif, animation=True, confirm_truncate=True).status_code, 201)

    def test_animation_must_be_boolean(self):
        resp = self.post_job(self.upload(self.short), animation="yes")
        self.assertEqual(resp.status_code, 422)
        self.assertEqual(resp.json()["error"]["code"], "invalid_request")


class WorkerAnimationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="anim worker "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.store = JobStore(self.root / "db" / "jobs.sqlite3")
        self.store.init()
        self.uploads = self.root / "uploads"
        self.uploads.mkdir()
        self.service = mock.Mock()
        self.service.convert.return_value = SimpleNamespace(output_path=self.root / "out.mp4")
        self.worker = Worker(self.store, self.service, self.uploads, poll_seconds=0.01)

    def run_job(self, **kw):
        params = dict(upload_id=uuid.uuid4().hex, file_type="video", format="mp4", mode="standard",
                      keep_audio=True, confirm_truncate=False)
        params.update(kw)
        job = self.store.create(**params)
        (self.uploads / f"{job.upload_id}.mp4").write_bytes(b"stub")
        self.worker._process(self.store.claim_next())
        return job

    def test_mp4_animation_job_passes_animation_flag(self):
        job = self.run_job(file_type="animation", keep_audio=None, confirm_truncate=True)
        self.service.convert.assert_called_once_with(
            self.uploads / f"{job.upload_id}.mp4", "standard", keep_audio=True, allow_truncation=True,
            job_id=job.job_id, animation=True)

    def test_regular_video_job_has_no_animation_flag(self):
        self.run_job()
        self.assertNotIn("animation", self.service.convert.call_args.kwargs)


@NEED_FF
@unittest.skipUnless(FONT, "нужен моноширинный жирный шрифт (DejaVu Sans Mono Bold или Consolas Bold)")
class ServiceAnimatedMp4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = Path(tempfile.mkdtemp(prefix="anim svc src "))
        cls.short = cls.src / "short.mp4"
        cls.long = cls.src / "long.mp4"
        make_mp4(cls.short, 2, audio=True)
        make_mp4(cls.long, 8, audio=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.src, ignore_errors=True)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="anim svc out "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.service = ConversionService(self.root, EngineConfig(font_path=FONT, workers=2))

    def test_short_mp4_animation_is_silent_and_keeps_mode(self):
        std = self.service.convert(self.short, "standard", animation=True)
        det = self.service.convert(self.short, "detailed", animation=True)
        self.assertEqual((std.input_kind, std.mode), (InputKind.ANIMATED_MP4, "standard"))
        self.assertEqual((det.input_kind, det.mode), (InputKind.ANIMATED_MP4, "detailed"))
        self.assertTrue(std.output_path.name.endswith("_ascii_anim.mp4"))
        self.assertTrue(det.output_path.name.endswith("_ascii_detailed_anim.mp4"))
        for result in (std, det):
            streams, _ = probe(result.output_path)
            self.assertNotIn("audio", streams)
            self.assertFalse(result.metadata["truncated"])

    def test_long_mp4_animation_needs_confirmation_and_is_cut(self):
        with self.assertRaises(ConversionError) as ctx:
            self.service.convert(self.long, animation=True)
        self.assertEqual(ctx.exception.code, "truncation_required")
        self.assertEqual(ctx.exception.details["limit_seconds"], 5.0)
        self.assertEqual(list(self.root.iterdir()), [])                 # каталог задачи после отказа удалён
        result = self.service.convert(self.long, animation=True, allow_truncation=True)
        streams, seconds = probe(result.output_path)
        self.assertNotIn("audio", streams)
        self.assertLessEqual(seconds, 5.1)
        self.assertTrue(result.metadata["truncated"])

    def test_regular_video_is_unchanged(self):
        result = self.service.convert(self.long)                       # 8 с со звуком: прежние правила видео
        self.assertEqual(result.input_kind, InputKind.VIDEO)
        streams, seconds = probe(result.output_path)
        self.assertIn("audio", streams)
        self.assertGreater(seconds, 7.5)


if __name__ == "__main__":
    unittest.main()
