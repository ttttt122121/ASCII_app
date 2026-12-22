"""Тесты защиты Backend от перегрузки: лимиты очереди и задач на загрузку, слоты загрузок и скачиваний,
настройки, адрес запуска и тексты бота.

Запуск: python -m unittest tests.test_overload_limits -v
API-тестам нужны httpx и python-multipart. Всё создаётся во временных директориях, конвертация не запускается.
"""
from __future__ import annotations

import asyncio
import gc
import shutil
import sys
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

from api import routes, uploads
from api.config import Settings, SettingsError, bind_address, is_local_host
from api.jobs import JobStore, QueueFullError, TooManyJobsError
from api.limits import ConcurrencyLimit, InspectionRunner, Limits
from api.main import create_app
from bot import texts
from tests.test_api import encode, multipart_body, noise
from tests.test_jobs import make_settings


def new_job(store: JobStore, upload_id: str = "a" * 32, **limits):
    return store.create(upload_id=upload_id, file_type="image", format="png", mode="standard",
                        keep_audio=None, confirm_truncate=False, **limits)


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        s = Settings.from_env({})
        self.assertEqual((s.max_pending_jobs, s.max_jobs_per_upload, s.max_concurrent_uploads,
                          s.max_concurrent_downloads), (10, 2, 2, 4))

    def test_from_env(self):
        s = Settings.from_env({"ASCII_API_MAX_PENDING_JOBS": "20", "ASCII_API_MAX_JOBS_PER_UPLOAD": "1",
                               "ASCII_API_MAX_CONCURRENT_UPLOADS": "3", "ASCII_API_MAX_CONCURRENT_DOWNLOADS": "8"})
        self.assertEqual((s.max_pending_jobs, s.max_jobs_per_upload, s.max_concurrent_uploads,
                          s.max_concurrent_downloads), (20, 1, 3, 8))

    def test_invalid_values_are_rejected_with_variable_name(self):
        for name in ("MAX_PENDING_JOBS", "MAX_JOBS_PER_UPLOAD", "MAX_CONCURRENT_UPLOADS", "MAX_CONCURRENT_DOWNLOADS"):
            for bad in ("0", "-1", "abc", "2.5", "1e3", "100000"):
                with self.assertRaises(SettingsError, msg=(name, bad)) as ctx:
                    Settings.from_env({f"ASCII_API_{name}": bad})
                self.assertIn(f"ASCII_API_{name}", str(ctx.exception))

    def test_direct_construction_is_validated(self):
        for bad in (0, -3, True, 2.5):
            with self.assertRaises(SettingsError):
                Settings(max_pending_jobs=bad)

    def test_existing_settings_still_work(self):
        self.assertEqual(Settings.from_env({"ASCII_API_JOB_TIMEOUT_SECONDS": "300"}).job_timeout_seconds, 300.0)


class BindAddressTests(unittest.TestCase):
    def test_default_is_loopback(self):
        self.assertEqual(bind_address({}), ("127.0.0.1", 8000))

    def test_local_addresses_are_allowed(self):
        for host in ("127.0.0.1", "localhost", "::1", "127.0.0.5"):
            self.assertEqual(bind_address({"ASCII_API_HOST": host, "ASCII_API_PORT": "9000"}), (host, 9000))
            self.assertTrue(is_local_host(host))

    def test_public_address_needs_explicit_permission(self):
        for host in ("0.0.0.0", "::", "192.168.1.5", "example.com"):
            with self.assertRaises(SettingsError, msg=host):
                bind_address({"ASCII_API_HOST": host})
            self.assertEqual(bind_address({"ASCII_API_HOST": host, "ASCII_API_ALLOW_PUBLIC_HOST": "1"})[0], host)

    def test_bad_port(self):
        for bad in ("0", "70000", "abc"):
            with self.assertRaises(SettingsError):
                bind_address({"ASCII_API_PORT": bad})


class ConcurrencyLimitTests(unittest.TestCase):
    def test_slots_and_idempotent_release(self):
        limit = ConcurrencyLimit(2)
        a, b = limit.try_acquire(), limit.try_acquire()
        self.assertIsNone(limit.try_acquire())
        a.release()
        a.release()                                         # повторное освобождение не увеличивает число слотов
        self.assertEqual(limit.active, 1)
        c = limit.try_acquire()
        self.assertIsNotNone(c)
        self.assertIsNone(limit.try_acquire())
        b.release(); c.release()
        self.assertEqual(limit.active, 0)

    def test_context_manager_releases_on_error(self):
        limit = ConcurrencyLimit(1)
        with self.assertRaises(RuntimeError):
            with limit.try_acquire():
                raise RuntimeError
        self.assertEqual(limit.active, 0)


class JobStoreLimitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="limits db "))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.store = JobStore(self.tmp / "db.sqlite3")
        self.store.init()

    def test_queue_limit_counts_queued_and_running(self):
        new_job(self.store, "a" * 32, max_pending=3)
        new_job(self.store, "b" * 32, max_pending=3)
        self.store.claim_next()                              # одна задача стала running: всё ещё активна
        new_job(self.store, "c" * 32, max_pending=3)
        with self.assertRaises(QueueFullError) as ctx:
            new_job(self.store, "d" * 32, max_pending=3)
        self.assertEqual(ctx.exception.limit, 3)

    def test_finished_jobs_free_the_queue(self):
        first = new_job(self.store, "a" * 32, max_pending=1)
        with self.assertRaises(QueueFullError):
            new_job(self.store, "b" * 32, max_pending=1)
        claimed = self.store.claim_next()
        self.assertEqual(claimed.job_id, first.job_id)
        self.store.fail(claimed.job_id, "internal_error")
        new_job(self.store, "b" * 32, max_pending=1)         # завершённая задача больше не занимает место

    def test_per_upload_limit(self):
        new_job(self.store, max_per_upload=2)
        new_job(self.store, max_per_upload=2)
        with self.assertRaises(TooManyJobsError):
            new_job(self.store, max_per_upload=2)
        new_job(self.store, "b" * 32, max_per_upload=2)      # другая загрузка не затронута

    def test_queue_full_takes_priority_and_nothing_is_inserted(self):
        new_job(self.store, max_pending=1, max_per_upload=1)
        with self.assertRaises(QueueFullError):
            new_job(self.store, max_pending=1, max_per_upload=1)
        self.assertEqual(self.store.count_active(), 1)

    def test_no_limits_keeps_previous_behaviour(self):
        for _ in range(30):
            new_job(self.store)

    def test_concurrent_creation_cannot_exceed_queue_limit(self):
        barrier = threading.Barrier(40)
        results = []

        def attempt(i):
            barrier.wait()
            try:
                new_job(self.store, f"{i:032x}", max_pending=10)
                return "ok"
            except QueueFullError:
                return "full"

        with ThreadPoolExecutor(40) as pool:
            results = list(pool.map(attempt, range(40)))
        self.assertEqual(results.count("ok"), 10)
        self.assertEqual(results.count("full"), 30)
        self.assertEqual(len(self.store.pending_cleanup()), 0)

    def test_concurrent_creation_cannot_exceed_per_upload_limit(self):
        barrier = threading.Barrier(20)

        def attempt(_):
            barrier.wait()
            try:
                new_job(self.store, max_pending=100, max_per_upload=2)
                return "ok"
            except TooManyJobsError:
                return "many"

        with ThreadPoolExecutor(20) as pool:
            results = list(pool.map(attempt, range(20)))
        self.assertEqual(results.count("ok"), 2)

    def test_limit_check_without_insert(self):
        new_job(self.store)
        self.store.check_limits("b" * 32, 5, 2)
        with self.assertRaises(QueueFullError):
            self.store.check_limits("b" * 32, 1, 2)


@unittest.skipIf(TestClient is None, "нужен httpx (pip install httpx)")
class ApiLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.png = encode(noise(), "PNG")

    def client(self, **settings) -> TestClient:
        root = Path(tempfile.mkdtemp(prefix="limits api "))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        settings.setdefault("min_free_disk_mb", 0.0)
        settings.setdefault("max_storage_mb", 0.0)
        client = TestClient(create_app(make_settings(root, **settings), run_worker=False))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.store = client.app.state.job_store
        return client

    def upload(self, client) -> str:
        resp = client.post("/uploads", files={"file": ("a.png", self.png, "image/png")})
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()["upload_id"]

    def assert_overloaded(self, resp, code, retry_after=True):
        self.assertEqual(resp.status_code, 429, resp.text)
        error = resp.json()["error"]
        self.assertEqual(error["code"], code)
        self.assertIn("limit", error["details"])
        self.assertEqual(resp.headers["Retry-After"], str(error["details"]["retry_after"]))
        self.assertGreater(int(resp.headers["Retry-After"]), 0)

    # --- очередь

    def test_queue_full_returns_429(self):
        client = self.client(max_pending_jobs=2, max_jobs_per_upload=5)
        uploads_ = [self.upload(client) for _ in range(3)]
        for upload_id in uploads_[:2]:
            resp = client.post("/jobs", json={"upload_id": upload_id})
            self.assertEqual(resp.status_code, 201, resp.text)       # формат успешного ответа прежний
            self.assertEqual(resp.json()["status"], "queued")
        resp = client.post("/jobs", json={"upload_id": uploads_[2]})
        self.assert_overloaded(resp, "queue_full")
        self.assertEqual(resp.json()["error"]["details"]["limit"], 2)

    def test_queue_frees_after_job_finishes(self):
        client = self.client(max_pending_jobs=1)
        first, second = self.upload(client), self.upload(client)
        job = client.post("/jobs", json={"upload_id": first}).json()
        self.assert_overloaded(client.post("/jobs", json={"upload_id": second}), "queue_full")
        self.store.claim_next()
        self.store.complete(job["job_id"], "x.png")
        self.assertEqual(client.post("/jobs", json={"upload_id": second}).status_code, 201)

    def test_too_many_jobs_per_upload(self):
        client = self.client(max_pending_jobs=10, max_jobs_per_upload=2)
        upload_id = self.upload(client)
        for mode in ("standard", "detailed"):
            self.assertEqual(client.post("/jobs", json={"upload_id": upload_id, "mode": mode}).status_code, 201)
        self.assert_overloaded(client.post("/jobs", json={"upload_id": upload_id}), "too_many_jobs")
        other = self.upload(client)
        self.assertEqual(client.post("/jobs", json={"upload_id": other}).status_code, 201)

    def test_concurrent_requests_cannot_exceed_queue_limit(self):
        client = self.client(max_pending_jobs=3, max_jobs_per_upload=10)
        ids = [self.upload(client) for _ in range(12)]
        with ThreadPoolExecutor(12) as pool:
            codes = list(pool.map(lambda u: client.post("/jobs", json={"upload_id": u}).status_code, ids))
        self.assertEqual(codes.count(201), 3, codes)
        self.assertEqual(codes.count(429), 9, codes)
        self.assertEqual(self.store.count_active(), 3)

    def test_validation_errors_are_unchanged(self):
        client = self.client()
        self.assertEqual(client.post("/jobs", json={"upload_id": "bad"}).status_code, 422)
        self.assertEqual(client.post("/jobs", json={"upload_id": "f" * 32}).status_code, 404)

    # --- загрузки

    def test_upload_busy_when_slots_taken(self):
        client = self.client(max_concurrent_uploads=1)
        limits = client.app.state.limits
        slot = limits.uploads.try_acquire()
        resp = client.post("/uploads", files={"file": ("a.png", self.png, "image/png")})
        self.assert_overloaded(resp, "upload_busy")
        slot.release()
        self.assertEqual(client.post("/uploads", files={"file": ("a.png", self.png, "image/png")}).status_code, 200)
        self.assertEqual(limits.uploads.active, 0)

    def test_upload_slot_released_after_errors(self):
        client = self.client(max_concurrent_uploads=1)
        limits = client.app.state.limits
        bad = client.post("/uploads", files={"file": ("a.png", b"not an image at all", "image/png")})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(limits.uploads.active, 0)
        with mock.patch.object(uploads, "inspect_file", side_effect=RuntimeError("boom")):
            resp = client.post("/uploads", files={"file": ("a.png", self.png, "image/png")})
        self.assertEqual(resp.status_code, 500)
        self.assertEqual(limits.uploads.active, 0)
        self.assertEqual(client.post("/uploads", files={"file": ("a.png", self.png, "image/png")}).status_code, 200)

    def test_oversized_declared_body_does_not_take_slot(self):
        client = self.client(max_concurrent_uploads=1)
        slot = client.app.state.limits.uploads.try_acquire()
        with mock.patch.object(uploads, "LIMITS", uploads.UploadLimits(image_bytes=10, gif_bytes=10, video_bytes=10,
                                                                        body_overhead=10)):
            resp = client.post("/uploads", files={"file": ("a.png", self.png, "image/png")})
        self.assertEqual(resp.status_code, 413)
        slot.release()

    def test_parallel_uploads_are_limited(self):
        client = self.client(max_concurrent_uploads=1)
        real = uploads.inspect_file

        def slow(*args, **kwargs):
            time.sleep(1.0)
            return real(*args, **kwargs)

        with mock.patch.object(uploads, "inspect_file", side_effect=slow):
            with ThreadPoolExecutor(2) as pool:
                futures = [pool.submit(client.post, "/uploads", files={"file": ("a.png", self.png, "image/png")})
                           for _ in range(2)]
                codes = sorted(f.result().status_code for f in futures)
        self.assertEqual(codes, [200, 429])
        self.assertEqual(client.app.state.limits.uploads.active, 0)

    # --- скачивания

    def completed_job(self, client) -> str:
        upload_id = self.upload(client)
        job = client.post("/jobs", json={"upload_id": upload_id}).json()
        job_dir = client.app.state.settings.output_root / job["job_id"]
        job_dir.mkdir(parents=True)
        result = job_dir / "r.png"
        result.write_bytes(self.png)
        self.store.claim_next()
        self.store.complete(job["job_id"], str(result))
        return job["job_id"]

    def test_download_busy_and_release(self):
        client = self.client(max_concurrent_downloads=1)
        job_id = self.completed_job(client)
        limits = client.app.state.limits
        slot = limits.downloads.try_acquire()
        self.assert_overloaded(client.get(f"/jobs/{job_id}/result"), "download_busy")
        slot.release()
        resp = client.get(f"/jobs/{job_id}/result")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.content, self.png)
        self.assertEqual(limits.downloads.active, 0)

    def test_download_slot_released_after_errors(self):
        client = self.client(max_concurrent_downloads=1)
        limits = client.app.state.limits
        self.assertEqual(client.get("/jobs/" + "f" * 32 + "/result").status_code, 404)
        self.assertEqual(limits.downloads.active, 0)
        upload_id = self.upload(client)
        job = client.post("/jobs", json={"upload_id": upload_id}).json()
        self.assertEqual(client.get(f"/jobs/{job['job_id']}/result").status_code, 409)      # ещё queued
        self.assertEqual(limits.downloads.active, 0)
        with mock.patch.object(self.store, "get", side_effect=RuntimeError("db")):
            self.assertEqual(client.get(f"/jobs/{job['job_id']}/result").status_code, 500)
        self.assertEqual(limits.downloads.active, 0)

    def test_polling_is_not_limited_by_slots(self):
        client = self.client(max_concurrent_uploads=1, max_concurrent_downloads=1)
        limits = client.app.state.limits
        slots = [limits.uploads.try_acquire(), limits.downloads.try_acquire()]
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(client.get("/jobs/" + "f" * 32).status_code, 404)
        for slot in slots:
            slot.release()


class SlotFileResponseTests(unittest.TestCase):
    """Слот скачивания освобождается при любом исходе отправки ответа, в том числе при обрыве и отмене."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="slot resp "))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.file = self.tmp / "f.bin"
        self.file.write_bytes(b"x" * 100_000)
        self.limit = ConcurrencyLimit(1)

    def run_response(self, send, receive=None):
        slot = self.limit.try_acquire()
        response = routes._SlotFileResponse(self.file, media_type="application/octet-stream", slot=slot)

        async def default_receive():
            await asyncio.sleep(3600)
        scope = {"type": "http", "method": "GET", "headers": []}
        return asyncio.run(response(scope, receive or default_receive, send))

    def test_released_after_success(self):
        sent = []

        async def send(message):
            sent.append(message)
        self.run_response(send)
        self.assertEqual(self.limit.active, 0)
        self.assertTrue(sent)

    def test_released_when_client_disconnects(self):
        async def send(message):
            raise OSError("клиент отключился")
        with self.assertRaises(BaseException):
            self.run_response(send)
        self.assertEqual(self.limit.active, 0)

    def test_released_when_cancelled(self):
        async def send(message):
            raise asyncio.CancelledError()
        try:
            self.run_response(send)
        except BaseException:
            # Starlette может обработать отмену внутри своей task group и не выпустить её наружу;
            # важно, что слот освобождён при любом исходе.
            pass
        self.assertEqual(self.limit.active, 0)

    def test_released_when_response_cannot_be_created(self):
        slot = self.limit.try_acquire()
        with self.assertRaises(Exception):
            routes._SlotFileResponse(self.tmp / "no" / "such", slot=slot, stat_result="bad")
        self.assertEqual(self.limit.active, 0)


class InspectionCancellationTests(unittest.TestCase):
    """Отмена HTTP-запроса не должна освобождать слот и удалять .partial, пока inspect_file ещё работает."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="inspect cancel "))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = make_settings(self.root)

    async def assert_idle(self, runner: InspectionRunner):
        """После сценария не должно остаться задач, ожидающих проверок и занятых разрешений."""
        await asyncio.sleep(0)
        self.assertEqual(runner.active, 0, "остались активные проверки")
        self.assertEqual(runner._pending, 0, "остались ожидающие проверки")
        self.assertEqual(runner._tasks, set(), "остались задачи проверок")
        self.assertTrue(runner._idle.is_set(), "раннер не перешёл в idle")
        self.assertEqual(runner._slots._value, runner.limit, "разрешения семафора не освобождены")

    def test_cancelled_upload_keeps_slot_and_partial_until_inspection_finishes(self):
        body, ctype = multipart_body([("file", "a.png", "image/png", encode(noise(), "PNG"))])
        state = SimpleNamespace(
            settings=self.settings,
            limits=Limits(1, 4),
            storage=SimpleNamespace(ensure_upload_space=lambda _n: None),
            inspections=InspectionRunner(1),
        )

        class Request:
            app = SimpleNamespace(state=state)
            headers = {"content-length": str(len(body)), "content-type": ctype}

            async def stream(self):
                yield body

        started, release = threading.Event(), threading.Event()
        seen = {}

        def blocked(path, expected):
            seen["path"] = path
            started.set()
            release.wait(5)
            return uploads.FileInfo("image", "png", 64, 48, None, None, None, False)

        async def scenario():
            try:
                with mock.patch.object(uploads, "inspect_file", side_effect=blocked):
                    task = asyncio.create_task(routes.create_upload(Request()))
                    self.assertTrue(await asyncio.to_thread(started.wait, 5))
                    task.cancel()
                    await asyncio.sleep(0.05)
                    self.assertFalse(task.done())
                    self.assertEqual(state.limits.uploads.active, 1)
                    self.assertTrue(seen["path"].exists(), "проверка ещё читает .partial")
                    release.set()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
            finally:
                release.set()
            self.assertEqual(state.limits.uploads.active, 0)
            self.assertEqual(list(self.settings.upload_root.iterdir()), [])
            await self.assert_idle(state.inspections)

        asyncio.run(scenario())

    def test_cancelled_job_inspection_keeps_inspection_permit(self):
        upload_id = uuid.uuid4().hex
        self.settings.upload_root.mkdir(parents=True, exist_ok=True)
        (self.settings.upload_root / f"{upload_id}.png").write_bytes(b"stub")
        store = JobStore(self.settings.database_path)
        store.init()
        state = SimpleNamespace(
            settings=self.settings,
            storage=SimpleNamespace(ensure_job_space=lambda: None, lock=threading.Lock()),
            job_store=store,
            inspections=InspectionRunner(1),
        )
        request = SimpleNamespace(app=SimpleNamespace(state=state))
        started, release = threading.Event(), threading.Event()

        def blocked(path, expected):
            started.set()
            release.wait(5)
            return uploads.FileInfo("image", "png", 64, 48, None, None, None, False)

        async def scenario():
            try:
                with mock.patch.object(uploads, "inspect_file", side_effect=blocked):
                    task = asyncio.create_task(routes.create_job(routes.JobCreateRequest(upload_id=upload_id), request))
                    self.assertTrue(await asyncio.to_thread(started.wait, 5))
                    task.cancel()
                    await asyncio.sleep(0.05)
                    self.assertFalse(task.done())
                    self.assertEqual(state.inspections.active, 1)
                    release.set()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
            finally:
                release.set()
            self.assertEqual(state.inspections.active, 0)
            self.assertEqual(store.count_active(), 0)
            await self.assert_idle(state.inspections)

        asyncio.run(scenario())

    def test_cancelled_inspection_holds_permit_and_bounds_background_work(self):
        async def scenario():
            runner = InspectionRunner(1)
            started_first, started_second, release = threading.Event(), threading.Event(), threading.Event()
            calls = 0

            def slow():
                nonlocal calls
                calls += 1
                (started_first if calls == 1 else started_second).set()
                release.wait(5)
                return calls

            first = asyncio.create_task(runner.run(slow))
            self.assertTrue(await asyncio.to_thread(started_first.wait, 5))
            second = asyncio.create_task(runner.run(slow))
            await asyncio.sleep(0.05)
            self.assertFalse(started_second.is_set(), "лимит проверок не соблюдён")
            try:
                first.cancel()
                await asyncio.sleep(0.05)
                self.assertFalse(first.done())
                self.assertEqual(runner.active, 1)
                self.assertFalse(started_second.is_set(), "отменённая проверка освободила разрешение раньше времени")
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await first
                self.assertTrue(await asyncio.to_thread(started_second.wait, 5))
                self.assertEqual(await second, 2)
            finally:
                release.set()
            await self.assert_idle(runner)

        asyncio.run(scenario())

    def test_stop_waits_for_running_inspection(self):
        async def scenario():
            runner = InspectionRunner(1)
            started, release = threading.Event(), threading.Event()

            def slow():
                started.set()
                release.wait(5)
                return "ok"

            task = asyncio.create_task(runner.run(slow))
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            stop = asyncio.create_task(runner.stop())
            try:
                await asyncio.sleep(0.05)
                self.assertFalse(stop.done(), "остановка не должна бросать работающую проверку")
                release.set()
                self.assertEqual(await task, "ok")
                await stop
                with self.assertRaises(RuntimeError):
                    await runner.run(lambda: None)
            finally:
                release.set()
            await self.assert_idle(runner)

        asyncio.run(scenario())

    def test_stop_does_not_start_inspections_waiting_for_semaphore(self):
        async def scenario():
            runner = InspectionRunner(1)
            started, release = threading.Event(), threading.Event()
            waiting_calls = []
            waiters = []

            def running():
                started.set()
                release.wait(5)
                return "running"

            def waiting():
                waiting_calls.append(1)
                return "waiting"

            first = asyncio.create_task(runner.run(running))
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            waiters = [asyncio.create_task(runner.run(waiting)) for _ in range(3)]
            await asyncio.sleep(0.05)
            self.assertEqual(runner.active, 1)
            stop = asyncio.create_task(runner.stop())
            try:
                await asyncio.sleep(0.05)
                self.assertFalse(stop.done(), "остановка ждёт работающую проверку")
                release.set()
                self.assertEqual(await first, "running")
                for waiter in waiters:
                    with self.assertRaises(RuntimeError):
                        await waiter
                await stop
                self.assertEqual(waiting_calls, [], "остановка не должна запускать ожидающие проверки")
            finally:
                release.set()
                for waiter in waiters:
                    waiter.cancel()
                await asyncio.gather(*waiters, return_exceptions=True)
            await self.assert_idle(runner)

        asyncio.run(scenario())

    def test_repeated_cancellation_waits_for_running_inspection(self):
        async def scenario():
            runner = InspectionRunner(1)
            started, release = threading.Event(), threading.Event()
            calls = 0

            def slow():
                nonlocal calls
                calls += 1
                started.set()
                release.wait(5)
                return "done"

            task = asyncio.create_task(runner.run(slow))
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            try:
                for _ in range(3):
                    task.cancel()
                    await asyncio.sleep(0.02)
                    self.assertFalse(task.done(), "повторная отмена не должна бросать проверку")
                    self.assertEqual(runner.active, 1)
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                release.set()
            self.assertEqual(calls, 1)
            await self.assert_idle(runner)

        asyncio.run(scenario())

    def test_exception_in_inspection_racing_with_cancellation_releases_everything(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            errors = []
            loop.set_exception_handler(lambda _loop, context: errors.append(context))
            runner = InspectionRunner(1)
            started, release = threading.Event(), threading.Event()

            def failing():
                started.set()
                release.wait(5)
                raise ValueError("boom")

            task = asyncio.create_task(runner.run(failing))
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            try:
                task.cancel()
                release.set()
                try:
                    await task
                except (asyncio.CancelledError, ValueError):
                    pass
                else:
                    self.fail("run() должен завершиться отменой или ошибкой inspect_file")
            finally:
                release.set()
            gc.collect()
            await asyncio.sleep(0)
            self.assertEqual(errors, [], "исключение фоновой проверки не было получено")
            await self.assert_idle(runner)

        asyncio.run(scenario())

    def test_cancelled_waiters_during_stop_do_not_hang_shutdown(self):
        async def scenario():
            runner = InspectionRunner(1)
            started, release = threading.Event(), threading.Event()
            waiting_calls = []
            waiters = []
            stop = None

            def running():
                started.set()
                release.wait(5)
                return "running"

            def waiting():
                waiting_calls.append(1)
                return "waiting"

            first = asyncio.create_task(runner.run(running))
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            try:
                waiters = [asyncio.create_task(runner.run(waiting)) for _ in range(3)]
                await asyncio.sleep(0.05)
                stop = asyncio.create_task(runner.stop())
                await asyncio.sleep(0.05)
                self.assertFalse(stop.done(), "остановка ждёт работающую проверку")
                for waiter in waiters:
                    waiter.cancel()
                results = await asyncio.gather(*waiters, return_exceptions=True)
                self.assertTrue(all(isinstance(r, asyncio.CancelledError) for r in results), results)
                await asyncio.sleep(0.05)
                self.assertFalse(stop.done(), "отмена ожидающих не должна бросать работающую проверку")
                release.set()
                self.assertEqual(await first, "running")
                await stop
                self.assertEqual(waiting_calls, [])
            finally:
                release.set()
                for waiter in waiters:
                    waiter.cancel()
                await asyncio.gather(first, *waiters, return_exceptions=True)
                if stop is not None:
                    await stop
            await self.assert_idle(runner)

        asyncio.run(scenario())


class BotTextsTests(unittest.TestCase):
    def test_new_errors_have_specific_russian_texts(self):
        for code in ("insufficient_storage", "queue_full", "too_many_jobs", "upload_busy", "download_busy"):
            text = texts.backend_error_text(code)
            self.assertNotEqual(text, texts.GENERIC_ERROR, code)
            self.assertRegex(text, "[а-яА-Я]")
        self.assertNotEqual(texts.job_error_text("job_timeout"), texts.GENERIC_ERROR)

    def test_existing_texts_unchanged(self):
        self.assertEqual(texts.backend_error_text("video_too_long"), "Видео слишком длинное: максимум 30 секунд.")
        self.assertEqual(texts.backend_error_text("unknown_code"), texts.GENERIC_ERROR)


if __name__ == "__main__":
    unittest.main()
