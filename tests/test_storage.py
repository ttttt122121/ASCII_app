"""Тесты жизненного цикла файлов: очистка загрузок и результатов, защита диска, настройки, миграция SQLite.

Запуск: python -m unittest tests.test_storage -v
Сроки проверяются передачей момента времени в StorageManager.sweep(now=...), поэтому ожиданий нет.
API-тестам нужны httpx и python-multipart. Всё создаётся во временных директориях.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tempfile
import time
import unittest
import uuid
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

from api import storage
from api.config import Settings, SettingsError
from api.convert_process import WORK_DIR_NAME, ProcessConverter
from api.jobs import (ERROR_WORKER_INTERRUPTED, STATUS_COMPLETED, STATUS_FAILED, STATUS_QUEUED, STATUS_RUNNING,
                      JobStore)
from api.main import create_app
from api.routes import _resolve_result
from api.storage import InsufficientStorage, StorageManager
from engine.service import ConversionError
from tests.test_api import encode, noise
from tests.test_jobs import make_settings

TTL = 900.0


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="milliseconds")


class StorageCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="storage test "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = make_settings(self.root)
        self.uploads, self.results = self.settings.upload_root, self.settings.output_root
        self.uploads.mkdir()
        self.results.mkdir()
        self.store = JobStore(self.settings.database_path)
        self.store.init()
        self.mgr = StorageManager(self.settings, self.store)
        self.now = time.time()
        patcher = mock.patch.object(storage.time, "sleep")        # повторы удаления без пауз
        patcher.start()
        self.addCleanup(patcher.stop)

    # --- помощники
    def add_upload(self, ext="png", age=0.0, size=10) -> str:
        upload_id = uuid.uuid4().hex
        path = self.uploads / f"{upload_id}.{ext}"
        path.write_bytes(b"x" * size)
        os.utime(path, (self.now - age, self.now - age))
        return upload_id

    def add_job(self, upload_id: str, status=STATUS_COMPLETED, finished: float | None = None, error=None,
                with_dir=True) -> str:
        """Задача в нужном статусе; finished - момент завершения (по умолчанию self.now); каталог с результатом."""
        job = self.store.create(upload_id=upload_id, file_type="image", format="png", mode="standard",
                                keep_audio=None, confirm_truncate=False)
        done = status in (STATUS_COMPLETED, STATUS_FAILED)
        moment = iso(self.now if finished is None else finished)
        result = None
        if with_dir:
            (self.results / job.job_id).mkdir()
            result = str(self.results / job.job_id / "photo_ascii.png")
            Path(result).write_bytes(b"png")
        with closing(sqlite3.connect(self.settings.database_path)) as conn, conn:
            conn.execute("UPDATE jobs SET status=?, error_code=?, finished_at=?, result_path=? WHERE job_id=?",
                         (status, error, moment if done else None, result if status == STATUS_COMPLETED else None,
                          job.job_id))
        return job.job_id

    def upload_exists(self, upload_id: str) -> bool:
        return (self.uploads / f"{upload_id}.png").exists()

    def job_dir_exists(self, job_id: str) -> bool:
        return (self.results / job_id).exists()


class UploadLifecycleTests(StorageCase):
    def test_unused_upload_removed_only_after_ttl(self):
        upload = self.add_upload()
        self.mgr.sweep(self.now + TTL - 1)
        self.assertTrue(self.upload_exists(upload))
        self.assertEqual(self.mgr.sweep(self.now + TTL + 1).uploads, 1)
        self.assertFalse(self.upload_exists(upload))

    def test_upload_of_active_job_is_never_removed(self):
        for status in (STATUS_QUEUED, STATUS_RUNNING):
            upload = self.add_upload()
            self.add_job(upload, status, with_dir=False)
            self.mgr.sweep(self.now + 10**7)
            self.assertTrue(self.upload_exists(upload), status)

    def test_shared_upload_lives_until_all_jobs_finished_plus_ttl(self):
        upload = self.add_upload()
        self.add_job(upload, STATUS_COMPLETED, finished=self.now)
        running = self.add_job(upload, STATUS_RUNNING, with_dir=False)
        self.mgr.sweep(self.now + 10**6)
        self.assertTrue(self.upload_exists(upload))                  # одна задача ещё идёт
        with closing(sqlite3.connect(self.settings.database_path)) as conn, conn:
            conn.execute("UPDATE jobs SET status=?, finished_at=? WHERE job_id=?",
                         (STATUS_FAILED, iso(self.now + 300), running))
        self.mgr.sweep(self.now + 300 + TTL - 1)
        self.assertTrue(self.upload_exists(upload))                  # срок считается от последней задачи
        self.mgr.sweep(self.now + 300 + TTL + 1)
        self.assertFalse(self.upload_exists(upload))

    def test_source_of_interrupted_job_waits_for_orphan_process(self):
        upload = self.add_upload()
        self.add_job(upload, STATUS_FAILED, error=ERROR_WORKER_INTERRUPTED, with_dir=False)
        self.mgr.sweep(self.now + TTL + 100)
        self.assertTrue(self.upload_exists(upload))                  # осиротевший процесс мог ещё читать файл
        self.mgr.sweep(self.now + TTL + self.settings.job_timeout_seconds + 100)
        self.assertFalse(self.upload_exists(upload))

    def test_job_created_during_sweep_keeps_upload(self):
        upload = self.add_upload(age=TTL + 100)
        real_due = self.mgr._upload_due
        calls = []

        def due(*args):
            result = real_due(*args)
            if not calls:                                             # между первой и повторной проверкой
                calls.append(1)
                self.add_job(upload, STATUS_QUEUED, with_dir=False)
            return result

        with mock.patch.object(self.mgr, "_upload_due", due):
            self.mgr.sweep(self.now)
        self.assertTrue(self.upload_exists(upload))

    def test_stale_partial_removed_fresh_kept(self):
        old, fresh = f".{uuid.uuid4().hex}.partial", f".{uuid.uuid4().hex}.partial"
        for name, age in ((old, TTL + 5), (fresh, 5)):
            path = self.uploads / name
            path.write_bytes(b"x")
            os.utime(path, (self.now - age, self.now - age))
        self.assertEqual(self.mgr.sweep(self.now).partials, 1)
        self.assertFalse((self.uploads / old).exists())
        self.assertTrue((self.uploads / fresh).exists())


class JobLifecycleTests(StorageCase):
    def test_result_removed_after_ttl_and_record_kept(self):
        upload = self.add_upload()
        job_id = self.add_job(upload, STATUS_COMPLETED)
        self.mgr.sweep(self.now + TTL - 1)
        self.assertTrue(self.job_dir_exists(job_id))
        self.assertEqual(self.mgr.sweep(self.now + TTL + 1).jobs, 1)
        self.assertFalse(self.job_dir_exists(job_id))
        job = self.store.get(job_id)
        self.assertEqual(job.status, STATUS_COMPLETED)               # запись осталась
        self.assertIsNotNone(job.result_deleted_at)
        self.assertIsNotNone(job.result_path)
        self.assertIsNone(_resolve_result(self.results, job))        # скачивание даст 404 result_not_found
        self.assertEqual(self.store.pending_cleanup(), [])

    def test_failed_job_files_removed_immediately(self):
        job_id = self.add_job(self.add_upload(), STATUS_FAILED, error="media_error", finished=self.now - 1)
        self.assertEqual(self.mgr.sweep(self.now).jobs, 1)
        self.assertFalse(self.job_dir_exists(job_id))
        self.assertEqual(self.store.get(job_id).error_code, "media_error")

    def test_interrupted_job_dir_waits_until_orphan_process_is_gone(self):
        job_id = self.add_job(self.add_upload(), STATUS_FAILED, error=ERROR_WORKER_INTERRUPTED)
        self.mgr.sweep(self.now + 60)
        self.assertTrue(self.job_dir_exists(job_id))
        self.mgr.sweep(self.now + self.settings.job_timeout_seconds + 100)
        self.assertFalse(self.job_dir_exists(job_id))

    def test_active_job_dir_is_never_removed(self):
        job_id = self.add_job(self.add_upload(), STATUS_RUNNING, with_dir=True)
        old = self.results / job_id / ".clip_ascii.partial.mp4"
        old.write_bytes(b"x")
        os.utime(old, (self.now - 10**6, self.now - 10**6))
        self.mgr.sweep(self.now + 10**7)
        self.assertTrue(old.exists())

    def test_locked_directory_is_retried_on_next_sweep(self):
        job_id = self.add_job(self.add_upload(), STATUS_FAILED, error="media_error", finished=self.now - 1)
        real, calls = shutil.rmtree, []

        def locked(path, *args, **kwargs):
            calls.append(path)
            if len(calls) <= storage.RETRY_ATTEMPTS:                  # весь первый проход файл занят
                raise PermissionError("файл занят другим процессом")
            return real(path, *args, **kwargs)

        with mock.patch.object(storage.shutil, "rmtree", locked):
            first = self.mgr.sweep(self.now)
            self.assertEqual((first.jobs, first.failed), (0, 1))
            self.assertTrue(self.job_dir_exists(job_id))
            self.assertIsNone(self.store.get(job_id).result_deleted_at)   # отметка только после удаления
            self.assertEqual(self.mgr.sweep(self.now).jobs, 1)
        self.assertFalse(self.job_dir_exists(job_id))

    def test_orphan_directory_without_record(self):
        old, fresh = uuid.uuid4().hex, uuid.uuid4().hex
        for name, age in ((old, TTL + 5), (fresh, 5)):
            path = self.results / name
            path.mkdir()
            (path / "a.png").write_bytes(b"x")
            for target in (path / "a.png", path):
                os.utime(target, (self.now - age, self.now - age))
        self.mgr.sweep(self.now)
        self.assertFalse((self.results / old).exists())
        self.assertTrue((self.results / fresh).exists())

    def test_work_dirs_follow_their_job(self):
        work = self.results / WORK_DIR_NAME
        work.mkdir()
        running = self.add_job(self.add_upload(), STATUS_RUNNING, with_dir=False)
        done = self.add_job(self.add_upload(), STATUS_FAILED, error="media_error", finished=self.now - TTL - 10,
                            with_dir=False)
        names = {}
        for label, job_id in (("running", running), ("done", done)):
            names[label] = work / f"{job_id}_abc"
            names[label].mkdir()
            os.utime(names[label], (self.now - 10**6, self.now - 10**6))
        self.mgr.sweep(self.now)
        self.assertTrue(names["running"].exists())
        self.assertFalse(names["done"].exists())


class SafetyTests(StorageCase):
    def test_foreign_files_are_never_touched(self):
        """Корень output/, база, чужие файлы в корнях задач и загрузок и каталоги с чужими именами остаются."""
        ancient = self.now - 10**7
        keep = [self.root / "old_result.png", self.root / "notes.txt", self.root / "other.sqlite3",
                self.uploads / "readme.txt", self.uploads / "photo.png", self.uploads / f"{uuid.uuid4().hex}.exe",
                self.uploads / "x.partial", self.results / "keep.txt"]
        for path in keep:
            path.write_bytes(b"data")
            os.utime(path, (ancient, ancient))
        alien = self.results / "my_folder"
        alien.mkdir()
        (alien / "file.txt").write_bytes(b"data")
        os.utime(alien, (ancient, ancient))
        keep_dirs = [alien, self.results / WORK_DIR_NAME]
        keep_dirs[1].mkdir()
        self.mgr.sweep(self.now + 10**7)
        keep.append(self.settings.database_path)
        self.assertTrue(all(p.exists() for p in keep + keep_dirs), [p for p in keep + keep_dirs if not p.exists()])
        self.assertTrue((alien / "file.txt").exists())

    def test_symlinked_job_directory_is_not_followed(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "precious.txt").write_bytes(b"data")
        job_id = self.add_job(self.add_upload(), STATUS_FAILED, error="media_error", finished=self.now - 1,
                              with_dir=False)
        try:
            os.symlink(outside, self.results / job_id, target_is_directory=True)
        except OSError:
            self.skipTest("нет прав на создание символических ссылок")
        self.mgr.sweep(self.now)
        self.assertTrue((outside / "precious.txt").exists())

    def test_result_path_outside_job_dir_is_not_deleted(self):
        outside = self.root / "outside.png"
        outside.write_bytes(b"data")
        job_id = self.add_job(self.add_upload(), STATUS_COMPLETED, finished=self.now - TTL - 5)
        with closing(sqlite3.connect(self.settings.database_path)) as conn, conn:
            conn.execute("UPDATE jobs SET result_path=? WHERE job_id=?", (str(outside), job_id))
        self.mgr.sweep(self.now)
        self.assertTrue(outside.exists())
        self.assertFalse(self.job_dir_exists(job_id))

    def test_unsafe_job_id_in_database_deletes_nothing(self):
        victim = self.root / "victim"
        victim.mkdir()
        job_id = self.add_job(self.add_upload(), STATUS_FAILED, error="x", finished=self.now - 1, with_dir=False)
        with closing(sqlite3.connect(self.settings.database_path)) as conn, conn:
            conn.execute("UPDATE jobs SET job_id=? WHERE job_id=?", ("../victim", job_id))
        self.mgr.sweep(self.now)
        self.assertTrue(victim.exists())


class DiskGuardTests(StorageCase):
    def manager(self, **kw) -> StorageManager:
        return StorageManager(replace(self.settings, **kw), self.store)

    def test_low_free_space_blocks_uploads_and_jobs(self):
        mgr = self.manager(min_free_disk_mb=1e7)                       # 10 ТБ свободного места заведомо нет
        self.assertRaises(InsufficientStorage, mgr.ensure_upload_space, 1)
        self.assertRaises(InsufficientStorage, mgr.ensure_job_space)

    def test_enough_space_and_disabled_checks_pass(self):
        self.manager(min_free_disk_mb=1, max_storage_mb=1024).ensure_upload_space(1024)
        self.manager(min_free_disk_mb=0, max_storage_mb=0).ensure_upload_space(10**12)

    def test_incoming_size_counts_against_free_space(self):
        with mock.patch.object(storage.shutil, "disk_usage", return_value=mock.Mock(free=100 * storage.MiB)):
            mgr = self.manager(min_free_disk_mb=50)
            mgr.ensure_upload_space(40 * storage.MiB)
            self.assertRaises(InsufficientStorage, mgr.ensure_upload_space, 60 * storage.MiB)

    def test_quota_counts_only_managed_files_and_never_deletes(self):
        upload = self.add_upload(size=2 * storage.MiB)
        job_id = self.add_job(self.add_upload(size=1), STATUS_RUNNING)
        (self.root / "unmanaged.bin").write_bytes(b"x" * 5 * storage.MiB)
        (self.uploads / "unmanaged.bin").write_bytes(b"x" * 5 * storage.MiB)
        mgr = self.manager(min_free_disk_mb=0, max_storage_mb=1)
        self.assertRaises(InsufficientStorage, mgr.ensure_upload_space, 1)
        self.assertRaises(InsufficientStorage, mgr.ensure_job_space)
        self.assertTrue(self.upload_exists(upload))                    # ради места ничего не удаляется
        self.assertTrue(self.job_dir_exists(job_id))
        roomy = self.manager(min_free_disk_mb=0, max_storage_mb=3)
        roomy.ensure_job_space()                                       # 2 МиБ + мелочь учтены, посторонние - нет
        self.assertRaises(InsufficientStorage, roomy.ensure_upload_space, 2 * storage.MiB)

    def test_unreadable_disk_usage_does_not_block(self):
        with mock.patch.object(storage.shutil, "disk_usage", side_effect=OSError("нет")):
            self.manager(min_free_disk_mb=10, max_storage_mb=0).ensure_job_space()


@unittest.skipIf(TestClient is None, "нужен httpx (pip install httpx)")
class ApiGuardTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="storage api "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.png = encode(noise(), "PNG")

    def client(self, **kw):
        settings = make_settings(self.root, **kw)
        client = TestClient(create_app(settings, run_worker=False))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client, settings

    def test_upload_and_job_rejected_when_disk_is_full(self):
        client, settings = self.client(min_free_disk_mb=1e7)
        up = client.post("/uploads", files={"file": ("p.png", self.png, "image/png")})
        self.assertEqual(up.status_code, 507, up.text)
        self.assertEqual(up.json()["error"]["code"], "insufficient_storage")
        self.assertEqual(list(settings.upload_root.iterdir()) if settings.upload_root.exists() else [], [])

        job = client.post("/jobs", json={"upload_id": uuid.uuid4().hex})
        self.assertEqual((job.status_code, job.json()["error"]["code"]), (507, "insufficient_storage"))

    def test_normal_flow_unchanged_when_space_is_available(self):
        client, settings = self.client()
        up = client.post("/uploads", files={"file": ("p.png", self.png, "image/png")})
        self.assertEqual(up.status_code, 200, up.text)
        job = client.post("/jobs", json={"upload_id": up.json()["upload_id"]})
        self.assertEqual(job.status_code, 201, job.text)

    def test_job_for_vanished_upload_is_404_and_not_stored(self):
        client, settings = self.client()
        up = client.post("/uploads", files={"file": ("p.png", self.png, "image/png")}).json()
        for path in settings.upload_root.iterdir():
            path.unlink()
        response = client.post("/jobs", json={"upload_id": up["upload_id"]})
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (404, "upload_not_found"))


class StoreAndSettingsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="storage store "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_old_database_is_migrated_without_losing_records(self):
        db = self.root / "old.sqlite3"
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, upload_id TEXT NOT NULL, status TEXT NOT NULL,"
                         " file_type TEXT NOT NULL, format TEXT NOT NULL, mode TEXT NOT NULL, keep_audio INTEGER,"
                         " confirm_truncate INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,"
                         " result_path TEXT, error_code TEXT)")
            conn.execute("INSERT INTO jobs VALUES ('a'||hex(randomblob(1)), 'u', 'completed', 'image', 'png',"
                         " 'standard', NULL, 0, '2026-01-01T00:00:00.000+00:00', '2026-01-01T00:05:00.000+00:00',"
                         " '/x/y.png', NULL)")
        store = JobStore(db)
        store.init()
        store.init()                                                    # повторный init безопасен
        (job,) = store.pending_cleanup()
        self.assertIsNone(job.finished_at)
        self.assertEqual(job.finish_time, "2026-01-01T00:05:00.000+00:00")     # запасной вариант: updated_at
        self.assertEqual(job.result_path, "/x/y.png")

    def test_finish_and_interrupt_record_finish_time(self):
        store = JobStore(self.root / "db.sqlite3")
        store.init()
        kw = dict(upload_id="u" * 32, file_type="image", format="png", mode="standard", keep_audio=None,
                  confirm_truncate=False)
        a, b = store.create(**kw), store.create(**kw)
        store.claim_next()
        store.claim_next()
        store.complete(a.job_id, "/r.png")
        self.assertIsNotNone(store.get(a.job_id).finished_at)
        self.assertEqual(store.fail_interrupted(), 1)
        interrupted = store.get(b.job_id)
        self.assertEqual((interrupted.status, interrupted.error_code), (STATUS_FAILED, ERROR_WORKER_INTERRUPTED))
        self.assertIsNotNone(interrupted.finished_at)
        self.assertEqual(len(store.for_upload("u" * 32)), 2)

    def test_mark_files_deleted_ignores_active_jobs(self):
        store = JobStore(self.root / "db.sqlite3")
        store.init()
        job = store.create(upload_id="u" * 32, file_type="image", format="png", mode="standard", keep_audio=None,
                           confirm_truncate=False)
        self.assertFalse(store.mark_files_deleted(job.job_id))

    def test_defaults(self):
        s = Settings.from_env({})
        self.assertEqual((s.upload_ttl_seconds, s.source_ttl_seconds, s.result_ttl_seconds, s.partial_max_age_seconds),
                         (900.0,) * 4)
        self.assertEqual((s.cleanup_interval_seconds, s.min_free_disk_mb, s.max_storage_mb), (60.0, 1024.0, 2048.0))

    def test_env_values(self):
        env = {"ASCII_API_UPLOAD_TTL_SECONDS": "120", "ASCII_API_SOURCE_TTL_SECONDS": "300",
               "ASCII_API_RESULT_TTL_SECONDS": "600", "ASCII_API_PARTIAL_MAX_AGE_SECONDS": "1800",
               "ASCII_API_CLEANUP_INTERVAL_SECONDS": "5", "ASCII_API_MIN_FREE_DISK_MB": "0",
               "ASCII_API_MAX_STORAGE_MB": "512.5"}
        s = Settings.from_env(env)
        self.assertEqual((s.upload_ttl_seconds, s.source_ttl_seconds, s.result_ttl_seconds, s.partial_max_age_seconds,
                          s.cleanup_interval_seconds, s.min_free_disk_mb, s.max_storage_mb),
                         (120.0, 300.0, 600.0, 1800.0, 5.0, 0.0, 512.5))

    def test_invalid_values_name_the_variable(self):
        cases = {"UPLOAD_TTL_SECONDS": ("0", "-5", "abc", "nan", "inf", "700000"),
                 "CLEANUP_INTERVAL_SECONDS": ("0", "90000"), "MIN_FREE_DISK_MB": ("-1", "x", "1e9"),
                 "MAX_STORAGE_MB": ("-0.5",), "JOB_TIMEOUT_SECONDS": ("0", "86401")}
        for name, values in cases.items():
            for raw in values:
                with self.assertRaisesRegex(SettingsError, f"ASCII_API_{name}", msg=f"{name}={raw}"):
                    Settings.from_env({f"ASCII_API_{name}": raw})
        with self.assertRaisesRegex(SettingsError, "ASCII_API_RESULT_TTL_SECONDS"):
            Settings(result_ttl_seconds=0)


class ProcessAndThreadTests(StorageCase):
    def test_failed_conversion_leaves_no_job_dir_and_no_temp_files(self):
        job_id = uuid.uuid4().hex
        converter = ProcessConverter(self.results, 60)
        with self.assertRaises(ConversionError) as ctx:
            converter.convert(self.root / "missing.png", job_id=job_id)
        self.assertEqual(ctx.exception.code, "file_not_found")
        self.assertFalse(self.job_dir_exists(job_id))
        self.assertEqual(list((self.results / WORK_DIR_NAME).iterdir()), [])      # служебные файлы убраны

    def test_background_thread_runs_initial_sweep_and_stops(self):
        upload = self.add_upload(age=TTL * 5)
        mgr = StorageManager(replace(self.settings, cleanup_interval_seconds=0.05), self.store)
        mgr.start()
        self.addCleanup(mgr.stop)
        deadline = time.monotonic() + 10
        while self.upload_exists(upload) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(self.upload_exists(upload))
        later = self.add_upload(age=TTL * 5)                           # повторные проходы продолжаются
        deadline = time.monotonic() + 10
        while self.upload_exists(later) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(self.upload_exists(later))
        mgr.stop()
        self.assertIsNone(mgr._thread)

    def test_backend_restart_recovers_interrupted_job(self):
        """Аварийное завершение: running -> failed при старте Worker, затем очистка убирает файлы после паузы."""
        upload = self.add_upload()
        job_id = self.add_job(upload, STATUS_RUNNING)
        self.assertEqual(self.store.fail_interrupted(), 1)
        self.mgr.sweep(time.time() + 60)
        self.assertTrue(self.job_dir_exists(job_id))
        self.mgr.sweep(time.time() + self.settings.job_timeout_seconds + 100)
        self.assertFalse(self.job_dir_exists(job_id))
        self.assertEqual(self.store.get(job_id).error_code, ERROR_WORKER_INTERRUPTED)


if __name__ == "__main__":
    unittest.main()
