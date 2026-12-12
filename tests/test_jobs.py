"""Тесты API задач: POST /jobs, GET /jobs/{job_id}, хранилище SQLite, настройка пути базы.

Запуск: python -m unittest tests.test_jobs -v
Нужны httpx и python-multipart; для MP4 ещё ffmpeg и ffprobe. Всё создаётся во временных директориях.
"""
from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
import unittest
import uuid
from contextlib import closing
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

from api.config import Settings
from api.jobs import JobStore
from api.main import create_app
from engine.service import ConversionService
from tests.test_api import FFMPEG, FFPROBE, encode, ff, make_gif, noise


def make_settings(root: Path, **kw) -> Settings:
    return Settings(output_root=root / "jobs", upload_root=root / "uploads",
                    database_path=root / "db" / "ascii_app.sqlite3", **kw)


@unittest.skipIf(TestClient is None, "нужен httpx (pip install httpx)")
class JobApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = Path(tempfile.mkdtemp(prefix="jobs src "))
        cls.png = encode(noise(), "PNG")
        cls.static_gif = encode(noise(), "GIF")
        cls.anim_gif = make_gif(4, 100)
        cls.long_gif = make_gif(3, 3000)             # 9 с
        if FFMPEG and FFPROBE:
            path = cls.src / "clip.mp4"
            ff("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=2", "-f", "lavfi",
               "-i", "sine=frequency=440:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path))
            cls.mp4 = path.read_bytes()
            path = cls.src / "long.mp4"
            ff("-f", "lavfi", "-i", "testsrc2=size=128x96:rate=2:duration=31", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", str(path))
            cls.mp4_long = path.read_bytes()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.src, ignore_errors=True)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="jobs root "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = make_settings(self.root)
        self.client = self.open_client(self.settings)

    def open_client(self, settings: Settings) -> TestClient:
        client = TestClient(create_app(settings))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def upload(self, data: bytes, name: str = "f.bin") -> str:
        resp = self.client.post("/uploads", files={"file": (name, data, "application/octet-stream")})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()["upload_id"]

    def post_job(self, upload_id: str, **body):
        return self.client.post("/jobs", json={"upload_id": upload_id, **body})

    def error(self, resp, status: int, code: str) -> dict:
        self.assertEqual(resp.status_code, status, resp.text)
        self.assertEqual(resp.json()["error"]["code"], code)
        return resp.json()["error"]

    # ---------------------------------------------------------------- создание

    def test_photo_job_created_queued_with_defaults(self):
        resp = self.post_job(self.upload(self.png))
        self.assertEqual(resp.status_code, 201, resp.text)
        body = resp.json()
        self.assertEqual((body["status"], body["file_type"], body["format"], body["mode"]),
                         ("queued", "image", "png", "standard"))
        self.assertIsNone(body["keep_audio"])
        self.assertFalse(body["confirm_truncate"])
        self.assertIsNone(body["result_path"])
        self.assertIsNone(body["error_code"])
        self.assertRegex(body["job_id"], r"^[0-9a-f]{32}$")
        self.assertEqual(body["created_at"], body["updated_at"])

    def test_detailed_mode_for_photo_and_static_gif(self):
        for data in (self.png, self.static_gif):
            body = self.post_job(self.upload(data), mode="detailed").json()
            self.assertEqual(body["mode"], "detailed")
        self.assertEqual(body["file_type"], "image")      # статичный GIF - обычное изображение

    def test_animated_gif_is_forced_to_standard(self):
        body = self.post_job(self.upload(self.anim_gif), mode="detailed").json()
        self.assertEqual((body["file_type"], body["mode"], body["keep_audio"]), ("animation", "standard", None))

    def test_long_gif_requires_confirmation(self):
        upload_id = self.upload(self.long_gif)
        err = self.error(self.post_job(upload_id), 422, "truncation_required")
        self.assertEqual(err["details"]["limit_seconds"], 5.0)
        self.error(self.post_job(upload_id, confirm_truncate=False), 422, "truncation_required")
        body = self.post_job(upload_id, confirm_truncate=True).json()
        self.assertTrue(body["confirm_truncate"])
        self.assertEqual(body["file_type"], "animation")

    def test_confirm_truncate_ignored_when_not_needed(self):
        self.assertFalse(self.post_job(self.upload(self.anim_gif), confirm_truncate=True).json()["confirm_truncate"])
        self.assertFalse(self.post_job(self.upload(self.png), confirm_truncate=True).json()["confirm_truncate"])

    @unittest.skipUnless(FFMPEG and FFPROBE, "нужны ffmpeg и ffprobe")
    def test_video_keep_audio(self):
        upload_id = self.upload(self.mp4)
        self.assertIs(self.post_job(upload_id).json()["keep_audio"], True)
        body = self.post_job(upload_id, keep_audio=False).json()
        self.assertEqual((body["file_type"], body["format"], body["keep_audio"]), ("video", "mp4", False))

    def test_keep_audio_ignored_for_non_video(self):
        self.assertIsNone(self.post_job(self.upload(self.png), keep_audio=False).json()["keep_audio"])

    @unittest.skipUnless(FFMPEG and FFPROBE, "нужны ffmpeg и ffprobe")
    def test_video_longer_than_limit_rejected(self):
        upload_id = self.upload_raw(self.mp4_long, "mp4")
        self.error(self.post_job(upload_id), 422, "video_too_long")

    def upload_raw(self, data: bytes, ext: str) -> str:
        """Кладёт файл в хранилище загрузок в обход проверок POST /uploads."""
        upload_id = uuid.uuid4().hex
        self.settings.upload_root.mkdir(parents=True, exist_ok=True)
        (self.settings.upload_root / f"{upload_id}.{ext}").write_bytes(data)
        return upload_id

    def test_each_job_gets_own_id_and_conversion_not_started(self):
        upload_id = self.upload(self.png)
        with mock.patch.object(ConversionService, "convert") as convert:
            first, second = self.post_job(upload_id).json(), self.post_job(upload_id).json()
        convert.assert_not_called()
        self.assertNotEqual(first["job_id"], second["job_id"])
        self.assertFalse(self.settings.output_root.exists())          # каталоги задач не создаются

    # ---------------------------------------------------------------- ошибки создания

    def test_unknown_and_malformed_upload_id(self):
        self.error(self.post_job(uuid.uuid4().hex), 404, "upload_not_found")
        for bad in ("../x", "abc", "A" * 32, "", "0" * 31 + "/", "a" * 32 + "x", "x" + "a" * 32):
            self.error(self.post_job(bad), 422, "invalid_request")

    def test_invalid_body(self):
        upload_id = self.upload(self.png)
        for body in ({"upload_id": upload_id, "mode": "fancy"}, {"upload_id": upload_id, "keep_audio": "yes"},
                     {"upload_id": upload_id, "confirm_truncate": 1}, {"upload_id": upload_id, "extra": 1}, {}):
            self.error(self.client.post("/jobs", json=body), 422, "invalid_request")
        self.error(self.client.post("/jobs", content=b"not json", headers={"content-type": "application/json"}),
                   422, "invalid_request")

    def test_corrupted_upload_rejected(self):
        upload_id = self.upload_raw(b"definitely not a png", "png")
        self.error(self.post_job(upload_id), 422, "invalid_file")

    def test_format_comes_from_extension_checked_against_content(self):
        upload_id = self.upload_raw(self.png, "gif")             # PNG под расширением .gif
        self.error(self.post_job(upload_id), 422, "invalid_file")

    def test_failed_job_is_not_stored(self):
        self.error(self.post_job(uuid.uuid4().hex), 404, "upload_not_found")
        with closing(sqlite3.connect(self.settings.database_path)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 0)

    # ---------------------------------------------------------------- получение

    def test_get_job_returns_same_data(self):
        created = self.post_job(self.upload(self.png), mode="detailed").json()
        resp = self.client.get(f"/jobs/{created['job_id']}")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), created)

    def test_get_unknown_job_404(self):
        self.error(self.client.get(f"/jobs/{uuid.uuid4().hex}"), 404, "job_not_found")
        self.error(self.client.get("/jobs/not-an-id"), 404, "job_not_found")

    # ---------------------------------------------------------------- SQLite

    def test_jobs_survive_backend_restart(self):
        created = self.post_job(self.upload(self.png), mode="detailed").json()
        restarted = self.open_client(make_settings(self.root))
        resp = restarted.get(f"/jobs/{created['job_id']}")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), created)

    def test_database_created_with_parent_directory(self):
        self.assertTrue(self.settings.database_path.is_file())
        with closing(sqlite3.connect(self.settings.database_path)) as conn:
            columns = [row[1] for row in conn.execute("PRAGMA table_info(jobs)")]
        self.assertEqual(columns, ["job_id", "upload_id", "status", "file_type", "format", "mode", "keep_audio",
                                   "confirm_truncate", "created_at", "updated_at", "result_path", "error_code"])


class JobStoreAndSettingsTests(unittest.TestCase):
    def test_store_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "nested" / "db.sqlite3")
            store.init()
            store.init()                                        # повторная инициализация безвредна
            job = store.create(upload_id="u" * 32, file_type="video", format="mp4", mode="standard",
                               keep_audio=False, confirm_truncate=False)
            self.assertEqual(store.get(job.job_id), job)
            self.assertIsNone(store.get("missing"))

    def test_database_path_setting(self):
        self.assertEqual(Settings().database_path.name, "ascii_app.sqlite3")
        self.assertEqual(Settings().database_path.parent.name, "output")
        with tempfile.TemporaryDirectory() as tmp:
            raw = str(Path(tmp) / "x.sqlite3")
            self.assertEqual(Settings.from_env({"ASCII_API_DATABASE_PATH": raw}).database_path, Path(raw).resolve())
        self.assertEqual(Settings.from_env({"ASCII_API_DATABASE_PATH": "  "}).database_path, Settings().database_path)


if __name__ == "__main__":
    unittest.main()
