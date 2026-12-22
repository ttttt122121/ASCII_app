"""Тесты API задач: POST /jobs, GET /jobs/{job_id}, скачивание результата, хранилище SQLite, Worker, настройка пути базы.

Запуск: python -m unittest tests.test_jobs -v
Нужны httpx и python-multipart; для MP4 ещё ffmpeg и ffprobe, для полного сценария Worker — Consolas Bold.
Всё создаётся во временных директориях.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import uuid
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

from api.config import Settings
from api.jobs import (ERROR_WORKER_INTERRUPTED, STATUS_COMPLETED, STATUS_FAILED, STATUS_QUEUED,
                      STATUS_RUNNING, JobStore)
from api.main import create_app
from api.worker import ERROR_FILE_NOT_FOUND, ERROR_INTERNAL, Worker
from engine.service import ConversionError, ConversionService
from tests.test_api import FFMPEG, FFPROBE, encode, ff, make_gif, noise

CONSOLAS = Path(r"C:\Windows\Fonts\consolab.ttf")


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
        client = TestClient(create_app(settings, run_worker=False))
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
        self.assertNotIn("result_path", body)
        self.assertIsNone(body["error_code"])
        self.assertRegex(body["job_id"], r"^[0-9a-f]{32}$")
        self.assertEqual(body["created_at"], body["updated_at"])

    def test_detailed_mode_for_photo_and_static_gif(self):
        for data in (self.png, self.static_gif):
            body = self.post_job(self.upload(data), mode="detailed").json()
            self.assertEqual(body["mode"], "detailed")
        self.assertEqual(body["file_type"], "image")      # статичный GIF - обычное изображение

    def test_animated_gif_keeps_requested_mode(self):
        for mode in ("standard", "detailed"):
            body = self.post_job(self.upload(self.anim_gif), mode=mode).json()
            self.assertEqual((body["file_type"], body["mode"], body["keep_audio"]), ("animation", mode, None))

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
                                   "confirm_truncate", "created_at", "updated_at", "result_path", "error_code",
                                   "finished_at", "result_deleted_at"])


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


class JobResultTests(unittest.TestCase):
    """Скачивание результата: MIME, Content-Disposition, статусы и защита от выхода за каталог задачи."""

    PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"result-bytes"
    MP4_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"result-bytes"

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="result root "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = make_settings(self.root)
        self.store = JobStore(self.settings.database_path)
        self.store.init()
        self.client = TestClient(create_app(self.settings, run_worker=False))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def new_job(self, **kw):
        params = dict(upload_id=uuid.uuid4().hex, file_type="image", format="png", mode="standard",
                      keep_audio=None, confirm_truncate=False)
        params.update(kw)
        return self.store.create(**params)

    def claimed(self, **kw):
        job = self.new_job(**kw)
        self.assertIsNotNone(self.store.claim_next())
        return job

    def completed(self, ext: str = "png", data: bytes | None = None, **kw):
        job = self.claimed(**kw)
        job_dir = self.settings.output_root / job.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        path = job_dir / f"result.{ext}"
        path.write_bytes(data if data is not None else (self.PNG_BYTES if ext == "png" else self.MP4_BYTES))
        self.assertTrue(self.store.complete(job.job_id, str(path)))
        return job, path

    def error(self, resp, status: int, code: str) -> dict:
        self.assertEqual(resp.status_code, status, resp.text)
        self.assertEqual(resp.json()["error"]["code"], code)
        return resp.json()["error"]

    # ---------------------------------------------------------------- успешная отдача

    def test_png_result_is_attachment(self):
        job, path = self.completed()
        resp = self.client.get(f"/jobs/{job.job_id}/result")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "image/png")
        self.assertTrue(resp.headers["content-disposition"].startswith("attachment"))
        self.assertIn(f"ascii_{job.job_id}.png", resp.headers["content-disposition"])
        self.assertEqual(resp.content, path.read_bytes())

    def test_mp4_result_is_attachment(self):
        job, path = self.completed(ext="mp4", data=self.MP4_BYTES,
                                   file_type="video", format="mp4", keep_audio=True)
        resp = self.client.get(f"/jobs/{job.job_id}/result")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "video/mp4")
        self.assertIn(f"ascii_{job.job_id}.mp4", resp.headers["content-disposition"])
        self.assertEqual(resp.content, path.read_bytes())

    def test_job_response_does_not_expose_result_path(self):
        job, _ = self.completed()
        body = self.client.get(f"/jobs/{job.job_id}").json()
        self.assertNotIn("result_path", body)
        self.assertEqual(body["status"], "completed")

    # ---------------------------------------------------------------- статусы

    def test_queued_and_running_return_409(self):
        running = self.claimed()                 # создан раньше, поэтому claim_next берёт именно его
        queued = self.new_job()
        for job, status in ((queued, "queued"), (running, "running")):
            err = self.error(self.client.get(f"/jobs/{job.job_id}/result"), 409, "job_not_completed")
            self.assertEqual(err["details"]["status"], status)

    def test_failed_returns_409_with_error_code(self):
        job = self.claimed()
        self.assertTrue(self.store.fail(job.job_id, "font_error"))
        err = self.error(self.client.get(f"/jobs/{job.job_id}/result"), 409, "job_failed")
        self.assertEqual(err["details"]["error_code"], "font_error")

    def test_unknown_job_returns_job_not_found(self):
        for job_id in (uuid.uuid4().hex, "not-an-id"):
            self.error(self.client.get(f"/jobs/{job_id}/result"), 404, "job_not_found")

    # ---------------------------------------------------------------- отсутствие и защита пути

    def test_missing_result_file_returns_result_not_found(self):
        job = self.claimed()
        missing = self.settings.output_root / job.job_id / "missing.png"
        self.assertTrue(self.store.complete(job.job_id, str(missing)))
        self.error(self.client.get(f"/jobs/{job.job_id}/result"), 404, "result_not_found")

    def test_result_outside_job_directory_is_rejected(self):
        outside = self.root / "outside.png"
        outside.write_bytes(self.PNG_BYTES)
        job = self.claimed()
        self.assertTrue(self.store.complete(job.job_id, str(outside)))
        self.error(self.client.get(f"/jobs/{job.job_id}/result"), 404, "result_not_found")

    def test_dotdot_path_outside_job_directory_is_rejected(self):
        outside = self.settings.output_root / "outside.png"
        outside.parent.mkdir(parents=True, exist_ok=True)
        outside.write_bytes(self.PNG_BYTES)
        job = self.claimed()
        traversal = self.settings.output_root / job.job_id / ".." / "outside.png"
        self.assertTrue(self.store.complete(job.job_id, str(traversal)))
        self.error(self.client.get(f"/jobs/{job.job_id}/result"), 404, "result_not_found")

    def test_directory_or_unknown_extension_is_rejected(self):
        job = self.claimed()
        job_dir = self.settings.output_root / job.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "fake.png").mkdir()
        self.assertTrue(self.store.complete(job.job_id, str(job_dir / "fake.png")))
        self.error(self.client.get(f"/jobs/{job.job_id}/result"), 404, "result_not_found")

        other = self.claimed()
        other_dir = self.settings.output_root / other.job_id
        other_dir.mkdir(parents=True, exist_ok=True)
        text = other_dir / "result.txt"
        text.write_text("not a result")
        self.assertTrue(self.store.complete(other.job_id, str(text)))
        self.error(self.client.get(f"/jobs/{other.job_id}/result"), 404, "result_not_found")

    def test_symlink_to_outside_is_rejected(self):
        outside = self.root / "outside.png"
        outside.write_bytes(self.PNG_BYTES)
        job = self.claimed()
        job_dir = self.settings.output_root / job.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        link = job_dir / "link.png"
        try:
            os.symlink(outside, link)
        except OSError as exc:
            self.skipTest(f"символические ссылки недоступны: {exc}")
        self.assertTrue(self.store.complete(job.job_id, str(link)))
        self.error(self.client.get(f"/jobs/{job.job_id}/result"), 404, "result_not_found")


class WorkerTests(unittest.TestCase):
    """Worker без HTTP: успех, коды ошибок, захват задач и старт после падения процесса."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="worker root "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.store = JobStore(self.root / "db" / "jobs.sqlite3")
        self.store.init()
        self.uploads = self.root / "uploads"
        self.uploads.mkdir()
        self.service = mock.Mock()
        self.worker = Worker(self.store, self.service, self.uploads, poll_seconds=0.01)

    def add_job(self, **kw):
        params = dict(upload_id=uuid.uuid4().hex, file_type="image", format="png", mode="standard",
                      keep_audio=None, confirm_truncate=False)
        params.update(kw)
        return self.store.create(**params)

    def add_upload(self, upload_id: str, ext: str = "png") -> Path:
        path = self.uploads / f"{upload_id}.{ext}"
        path.write_bytes(b"stub")
        return path

    def claim(self):
        job = self.store.claim_next()
        self.assertIsNotNone(job)
        return job

    def saved(self, job):
        saved = self.store.get(job.job_id)
        self.assertIsNotNone(saved)
        return saved

    def wait_status(self, job_id: str, status: str, timeout: float = 5.0):
        deadline = time.monotonic() + timeout
        saved = self.store.get(job_id)
        while time.monotonic() < deadline:
            if saved is not None and saved.status == status:
                return saved
            time.sleep(0.01)
            saved = self.store.get(job_id)
        return saved

    # ---------------------------------------------------------------- обработка

    def test_successful_conversion_is_saved_as_completed(self):
        job = self.add_job()
        upload = self.add_upload(job.upload_id)
        out = self.root / "jobs" / job.job_id / "photo_ascii.png"
        self.service.convert.return_value = SimpleNamespace(output_path=out)

        self.worker._process(self.claim())

        self.service.convert.assert_called_once_with(
            upload, "standard", keep_audio=True, allow_truncation=False, job_id=job.job_id)
        saved = self.saved(job)
        self.assertEqual((saved.status, saved.result_path, saved.error_code),
                         (STATUS_COMPLETED, str(out), None))

    def test_video_options_are_passed_to_service(self):
        job = self.add_job(file_type="video", format="mp4", mode="detailed",
                           keep_audio=False, confirm_truncate=True)
        upload = self.add_upload(job.upload_id, "mp4")
        self.service.convert.return_value = SimpleNamespace(output_path=self.root / "out.mp4")

        self.worker._process(self.claim())

        self.service.convert.assert_called_once_with(
            upload, "detailed", keep_audio=False, allow_truncation=True, job_id=job.job_id)

    def test_conversion_error_code_is_saved(self):
        job = self.add_job()
        self.add_upload(job.upload_id)
        self.service.convert.side_effect = ConversionError("font_error", "нет шрифта")

        self.worker._process(self.claim())

        saved = self.saved(job)
        self.assertEqual((saved.status, saved.result_path, saved.error_code),
                         (STATUS_FAILED, None, "font_error"))

    def test_unexpected_exception_becomes_internal_error(self):
        job = self.add_job()
        self.add_upload(job.upload_id)
        self.service.convert.side_effect = RuntimeError("boom")

        self.worker._process(self.claim())

        saved = self.saved(job)
        self.assertEqual((saved.status, saved.result_path, saved.error_code),
                         (STATUS_FAILED, None, ERROR_INTERNAL))

    def test_missing_upload_file_is_file_not_found(self):
        job = self.add_job()

        self.worker._process(self.claim())

        self.service.convert.assert_not_called()
        saved = self.saved(job)
        self.assertEqual((saved.status, saved.error_code), (STATUS_FAILED, ERROR_FILE_NOT_FOUND))

    def test_worker_loop_processes_queued_job(self):
        job = self.add_job()
        self.add_upload(job.upload_id)
        self.service.convert.return_value = SimpleNamespace(output_path=self.root / "result.png")

        self.worker.start()
        self.addCleanup(self.worker.stop)

        saved = self.wait_status(job.job_id, STATUS_COMPLETED)
        self.assertEqual((saved.status, saved.error_code), (STATUS_COMPLETED, None))

    # ---------------------------------------------------------------- старт и очередь

    def test_running_jobs_become_worker_interrupted_on_start(self):
        job = self.add_job()
        self.claim()                                  # имитация задачи, оборванной прошлым процессом

        self.worker.start()
        self.worker.stop()

        saved = self.saved(job)
        self.assertEqual((saved.status, saved.error_code),
                         (STATUS_FAILED, ERROR_WORKER_INTERRUPTED))

    def test_claim_next_is_atomic_across_threads(self):
        jobs = [self.add_job() for _ in range(20)]
        expected = {job.job_id for job in jobs}
        claimed: list[str] = []
        errors: list[BaseException] = []
        lock = threading.Lock()

        def drain():
            try:
                while True:
                    job = self.store.claim_next()
                    if job is None:
                        return
                    with lock:
                        claimed.append(job.job_id)
            except BaseException as exc:                # noqa: BLE001 - ошибка потока должна попасть в тест
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=drain) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)

        self.assertFalse(any(thread.is_alive() for thread in threads), "поток захвата не завершился")
        self.assertEqual(errors, [])
        self.assertEqual(len(claimed), len(expected))
        self.assertEqual(set(claimed), expected)       # ни одна задача не захвачена дважды
        for job in jobs:
            self.assertEqual(self.store.get(job.job_id).status, STATUS_RUNNING)
        self.assertIsNone(self.store.claim_next())

    def test_stop_waits_for_current_job_and_takes_no_new_tasks(self):
        first, second = self.add_job(), self.add_job()
        self.add_upload(first.upload_id)
        self.add_upload(second.upload_id)
        started, release = threading.Event(), threading.Event()
        calls: list[str] = []

        def convert(*args, **kwargs):
            calls.append(kwargs["job_id"])
            started.set()
            self.assertTrue(release.wait(5), "тест не снял блокировку конвертации")
            return SimpleNamespace(output_path=self.root / "result.png")

        self.service.convert.side_effect = convert
        self.worker.start()
        self.addCleanup(self.worker.stop)
        self.assertTrue(started.wait(5), "Worker не начал задачу")

        stopper = threading.Thread(target=self.worker.stop)
        stopper.start()
        time.sleep(0.1)
        self.assertTrue(stopper.is_alive(), "stop не ждёт текущую задачу")

        release.set()
        stopper.join(5)
        self.assertFalse(stopper.is_alive())
        self.assertEqual(self.saved(first).status, STATUS_COMPLETED)
        self.assertEqual(self.saved(second).status, STATUS_QUEUED)   # после остановки очередь не берётся
        self.assertEqual(calls, [first.job_id])


@unittest.skipUnless(TestClient is not None, "нужен httpx (pip install httpx)")
@unittest.skipUnless(CONSOLAS.is_file(), "нужен Consolas Bold (Windows)")
class WorkerEndToEndTests(unittest.TestCase):
    def test_upload_job_completes_and_result_file_exists(self):
        root = Path(tempfile.mkdtemp(prefix="worker e2e "))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        settings = make_settings(root)
        png = encode(noise((48, 36)), "PNG")

        with TestClient(create_app(settings)) as client:
            up = client.post("/uploads", files={"file": ("photo.png", png, "image/png")})
            self.assertEqual(up.status_code, 200, up.text)
            created = client.post("/jobs", json={"upload_id": up.json()["upload_id"], "mode": "detailed"})
            self.assertEqual(created.status_code, 201, created.text)
            job_id = created.json()["job_id"]

            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                body = client.get(f"/jobs/{job_id}").json()
                if body["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)

            self.assertEqual(body["status"], "completed", body)
            self.assertIsNone(body["error_code"])
            self.assertNotIn("result_path", body)
            stored = JobStore(settings.database_path).get(job_id)
            result = Path(stored.result_path)
            self.assertTrue(result.is_file(), result)
            self.assertEqual(result.parent.resolve(), (settings.output_root / job_id).resolve())

            download = client.get(f"/jobs/{job_id}/result")
            self.assertEqual(download.status_code, 200)
            self.assertEqual(download.headers["content-type"], "image/png")
            self.assertIn(f"ascii_{job_id}.png", download.headers["content-disposition"])
            self.assertEqual(download.content, result.read_bytes())


if __name__ == "__main__":
    unittest.main()
