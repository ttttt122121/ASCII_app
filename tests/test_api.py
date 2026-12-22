"""Тесты API загрузки файлов: POST /uploads, настройки папки загрузок.

Запуск: python -m unittest tests.test_api -v
Нужны httpx (для fastapi.testclient) и python-multipart; для MP4 ещё ffmpeg и ffprobe.
Все файлы создаются во временных директориях; рабочий output/ не используется.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, features

try:
    from fastapi.testclient import TestClient
except ImportError:                      # httpx не установлен
    TestClient = None

from api import uploads
from api.config import Settings, SettingsError
from api.main import create_app
from engine.media import MediaError
from engine.service import ConversionService

FFMPEG, FFPROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")
HAS_WEBP = features.check("webp")
JPEG_MAGIC = b"\xff\xd8\xff"


def noise(size=(64, 48), shift=0) -> Image.Image:
    """Шум плохо сжимается: файлы получаются достаточно большими для проверки обрезки."""
    return Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3))


def encode(img: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


def make_gif(frames: int, duration: int, size=(64, 48)) -> bytes:
    imgs = [noise(size) for _ in range(frames)]
    return encode(imgs[0], "GIF", save_all=True, append_images=imgs[1:], duration=duration, loop=0)


def ff(*args):
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True,
                   stdin=subprocess.DEVNULL, capture_output=True)


def multipart_body(parts, boundary="testboundary") -> tuple[bytes, str]:
    """Сырое multipart-тело: parts - список (name, filename | None, content_type | None, data)."""
    out = b""
    for name, filename, ctype, data in parts:
        disp = f'form-data; name="{name}"'.encode()
        if filename is not None:
            disp += b'; filename="' + (filename.encode() if isinstance(filename, str) else filename) + b'"'
        out += b"--" + boundary.encode() + b"\r\nContent-Disposition: " + disp + b"\r\n"
        if ctype:
            out += b"Content-Type: " + ctype.encode() + b"\r\n"
        out += b"\r\n" + data + b"\r\n"
    return out + b"--" + boundary.encode() + b"--\r\n", f"multipart/form-data; boundary={boundary}"


def limits(**kw):
    return mock.patch.object(uploads, "LIMITS", replace(uploads.LIMITS, **kw))


def database_state(path: Path):
    """Содержимое файла БД и строки задач для проверки, что тесты не трогают реальную базу."""
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            rows = conn.execute(
                "SELECT job_id, status, updated_at, result_deleted_at FROM jobs ORDER BY job_id").fetchall()
    except (OSError, sqlite3.Error):
        return None
    return hashlib.sha256(data).hexdigest(), rows


@unittest.skipIf(TestClient is None, "нужен httpx (pip install httpx)")
class UploadApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = Path(tempfile.mkdtemp(prefix="api src "))
        cls.png = encode(noise(), "PNG")
        cls.jpg = encode(noise(), "JPEG")
        cls.webp = encode(noise(), "WEBP") if HAS_WEBP else None
        cls.static_gif = encode(noise(), "GIF")
        cls.anim_gif = make_gif(4, 100)                       # 0.4 с
        cls.long_gif = make_gif(3, 3000)                      # 9 с
        cls.zero_delay_gif = make_gif(60, 0, (16, 16))        # задержка 0 -> по 100 мс -> 6 с
        if FFMPEG and FFPROBE:
            def video(name: str, *args) -> bytes:
                path = cls.src / name
                ff(*args, str(path))
                return path.read_bytes()

            cls.mp4 = video("clip.mp4", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=2",
                            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac")
            cls.mp4_30 = video("exact30.mp4", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=2:duration=30",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p")
            cls.mp4_over = video("over30.mp4", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=5:duration=30.2",
                                 "-c:v", "libx264", "-pix_fmt", "yuv420p")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.src, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="api test "))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.uploads = self.tmp / "uploads"
        self.jobs = self.tmp / "jobs"
        self.db = self.tmp / "db"
        self.settings = Settings(output_root=self.jobs, upload_root=self.uploads,
                                 database_path=self.db / "ascii_app.sqlite3", log_level="WARNING")
        self.assertNotEqual(self.settings.database_path.resolve(), Settings().database_path.resolve(),
                            "тестовое приложение не должно открывать реальную БД")
        self.client = TestClient(create_app(self.settings))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    # ------------------------------------------------------------------ helpers

    def post(self, data: bytes, name: str = "file.bin", mime: str = "application/octet-stream", field: str = "file"):
        return self.client.post("/uploads", files={field: (name, data, mime)})

    def stored(self) -> list[str]:
        """Всё, что лежит в корне загрузок (включая временные .partial)."""
        return sorted(p.name for p in self.uploads.iterdir()) if self.uploads.exists() else []

    def assert_rejected(self, resp, status: int, code: str):
        self.assertEqual(resp.status_code, status, resp.text)
        body = resp.json()
        self.assertEqual(body["error"]["code"], code)
        self.assertTrue(body["error"]["message"])
        self.assertEqual(self.stored(), [], "после ошибки в хранилище не должно быть файлов")
        return body["error"]

    def assert_ok(self, resp, **expected):
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        for key, value in expected.items():
            self.assertEqual(body[key], value, key)
        files = self.stored()
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0], f"{body['upload_id']}.{uploads.EXTENSIONS[body['format']]}")
        return body

    # ------------------------------------------------------------------ успешные загрузки

    def test_test_app_uses_temporary_database_and_does_not_touch_real_one(self):
        real_db = Settings().database_path.resolve()
        self.assertNotEqual(self.settings.database_path.resolve(), real_db)
        self.assertTrue(self.settings.database_path.resolve().is_relative_to(self.tmp.resolve()))
        self.assertEqual(self.client.app.state.settings.database_path, self.settings.database_path)
        self.assertTrue(self.settings.database_path.is_file())
        before = database_state(real_db)
        resp = self.post(self.png, "a.png")
        self.assertEqual(resp.status_code, 200, resp.text)
        if before is not None:
            self.assertEqual(database_state(real_db), before, "запуск тестового приложения изменил реальную БД")

    def test_images_saved_in_configured_dir_without_conversion(self):
        cases = [("photo.jpg", self.jpg, "image/jpeg", "jpeg"), ("photo.jpeg", self.jpg, "image/jpeg", "jpeg"),
                 ("photo.png", self.png, "image/png", "png")]
        if self.webp:
            cases.append(("photo.webp", self.webp, "image/webp", "webp"))
        for name, data, mime, fmt in cases:
            with self.subTest(name), mock.patch.object(ConversionService, "convert", side_effect=AssertionError("конвертация")):
                shutil.rmtree(self.uploads, ignore_errors=True)
                body = self.assert_ok(self.post(data, name, mime), status="ready", file_type="image", format=fmt,
                                      original_filename=name, size_bytes=len(data), duration_seconds=None,
                                      requires_confirmation=False, width=64, height=48)
                self.assertEqual((self.uploads / f"{body['upload_id']}.{uploads.EXTENSIONS[fmt]}").read_bytes(), data)
        self.assertFalse(self.jobs.exists(), "загрузка не должна создавать задачи и результаты")

    def test_static_gif_is_image(self):
        body = self.assert_ok(self.post(self.static_gif, "s.gif"), status="ready", file_type="image", format="gif",
                              frame_count=1, duration_seconds=None, requires_confirmation=False)
        self.assertIsNone(body["max_processing_seconds"])

    def test_short_animated_gif_ready(self):
        self.assert_ok(self.post(self.anim_gif, "a.gif"), status="ready", file_type="animation", format="gif",
                       frame_count=4, duration_seconds=0.4, requires_confirmation=False, max_processing_seconds=5.0)

    def test_long_gif_requires_confirmation_and_is_kept(self):
        body = self.assert_ok(self.post(self.long_gif, "long.gif"), status="requires_confirmation",
                              file_type="animation", format="gif", frame_count=3, duration_seconds=9.0,
                              requires_confirmation=True, max_processing_seconds=5.0)
        self.assertEqual((self.uploads / f"{body['upload_id']}.gif").read_bytes(), self.long_gif)   # не обрезан

    def test_gif_duration_uses_engine_delay_rule(self):
        """Задержка 0 считается 100 мс, как в движке: 60 кадров = 6 с > 5 с."""
        self.assert_ok(self.post(self.zero_delay_gif, "z.gif"), status="requires_confirmation", duration_seconds=6.0)

    def test_gif_at_limit_is_not_flagged(self):
        self.assert_ok(self.post(make_gif(5, 1000), "five.gif"), status="ready", duration_seconds=5.0)

    @unittest.skipUnless(FFMPEG and FFPROBE, "нужны ffmpeg и ffprobe")
    def test_mp4_ready(self):
        body = self.assert_ok(self.post(self.mp4, "clip.mp4", "video/mp4"), status="ready", file_type="video",
                              format="mp4", has_audio=True, width=160, height=120, requires_confirmation=False)
        self.assertAlmostEqual(body["duration_seconds"], 2.0, places=1)

    @unittest.skipUnless(FFMPEG and FFPROBE, "нужны ffmpeg и ffprobe")
    def test_mp4_exactly_30_seconds_accepted_and_longer_rejected(self):
        self.assert_ok(self.post(self.mp4_30, "exact.mp4"), status="ready")
        shutil.rmtree(self.uploads)
        err = self.assert_rejected(self.post(self.mp4_over, "over.mp4"), 422, "video_too_long")
        self.assertGreater(err["details"]["duration_seconds"], 30)
        self.assertEqual(err["details"]["max_seconds"], 30)

    # ------------------------------------------------------------------ размер

    def test_size_limit_boundary(self):
        with limits(image_bytes=len(self.png)):
            self.assert_ok(self.post(self.png, "ok.png"))
        shutil.rmtree(self.uploads)
        with limits(image_bytes=len(self.png) - 1):
            err = self.assert_rejected(self.post(self.png, "big.png"), 413, "file_too_large")
            self.assertEqual(err["details"]["max_bytes"], len(self.png) - 1)

    def test_size_limit_depends_on_real_type(self):
        with limits(image_bytes=10, gif_bytes=10 ** 6):                 # GIF проходит по своему лимиту
            self.assert_ok(self.post(self.anim_gif, "a.gif"))
        shutil.rmtree(self.uploads)
        with limits(image_bytes=10 ** 6, gif_bytes=10):
            self.assert_rejected(self.post(self.anim_gif, "a.png"), 413, "file_too_large")   # имя не важно

    @unittest.skipUnless(FFMPEG and FFPROBE, "нужны ffmpeg и ffprobe")
    def test_video_size_limit(self):
        with limits(video_bytes=len(self.mp4) - 1):
            self.assert_rejected(self.post(self.mp4, "clip.mp4"), 413, "file_too_large")

    def test_declared_content_length_over_maximum_rejected_without_reading(self):
        with limits(image_bytes=100, gif_bytes=100, video_bytes=100, body_overhead=100):
            body, ctype = multipart_body([("file", "a.png", "image/png", b"\x89PNG\r\n\x1a\n" + b"0" * 5000)])
            err = self.assert_rejected(self.client.post("/uploads", content=body, headers={"content-type": ctype}),
                                       413, "file_too_large")
            self.assertEqual(err["details"]["max_bytes"], 200)

    def test_limit_stops_reading_stream(self):
        """Лимит проверяется по мере чтения: после превышения поток больше не читается."""
        data = b"\x89PNG\r\n\x1a\n" + b"\0" * 100_000
        body, ctype = multipart_body([("file", "a.png", "image/png", data)])
        chunks = [body[i:i + 1000] for i in range(0, len(body), 1000)]
        consumed = []

        async def stream():
            for chunk in chunks:
                consumed.append(1)
                yield chunk

        with limits(image_bytes=5000):
            with self.assertRaises(uploads.UploadError) as ctx:
                asyncio.run(uploads.receive_file(stream(), ctype, self.uploads))
        self.assertEqual(ctx.exception.status, 413)
        self.assertLessEqual(len(consumed), 8)
        self.assertLess(len(consumed), len(chunks))
        self.assertEqual(self.stored(), [])

    def test_large_upload_streams_to_disk_in_blocks(self):
        """Файл больше блока записи (1 МБ) сохраняется целиком и без искажений."""
        img = Image.frombytes("RGB", (900, 900), os.urandom(900 * 900 * 3))
        data = encode(img, "PNG", compress_level=0)
        self.assertGreater(len(data), 2 * uploads.FLUSH_BYTES)
        self.assert_ok(self.post(data, "big.png"), format="png", size_bytes=len(data))
        self.assertEqual(next(self.uploads.iterdir()).read_bytes(), data)

    # ------------------------------------------------------------------ подмена расширения и MIME

    def test_extension_is_not_trusted(self):
        """Формат определяется по содержимому, имя на диске - сгенерированное."""
        body = self.assert_ok(self.post(self.jpg, "photo.png", "image/png"), format="jpeg", original_filename="photo.png")
        self.assertTrue(self.stored()[0].endswith(".jpg"))
        shutil.rmtree(self.uploads)
        self.assert_ok(self.post(self.png, "movie.mp4", "video/mp4"), format="png", file_type="image")
        shutil.rmtree(self.uploads)
        self.assert_ok(self.post(self.anim_gif, "anim.jpg"), format="gif", file_type="animation")
        self.assertRegex(body["upload_id"], r"^[0-9a-f]{32}$")

    def test_text_with_image_extension_rejected(self):
        for name in ("fake.png", "fake.jpg", "fake.gif", "fake.mp4", "fake.webp"):
            with self.subTest(name):
                self.assert_rejected(self.post(b"this is just text, not an image at all", name), 400, "unsupported_format")

    def test_forged_mime_type_ignored(self):
        self.assert_rejected(self.post(b"<html>not an image</html>", "a.png", "image/png"), 400, "unsupported_format")
        self.assert_rejected(self.post(b"plain text file....", "a.mp4", "video/mp4"), 400, "unsupported_format")
        self.assert_ok(self.post(self.png, "a.txt", "text/plain"), format="png")        # настоящий PNG с чужим MIME

    @unittest.skipUnless(FFMPEG and FFPROBE, "нужны ffmpeg и ffprobe")
    def test_mp4_signature_with_wrong_content_and_non_mp4_brands(self):
        heic = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00heicmif1" + os.urandom(100)
        self.assert_rejected(self.post(heic, "photo.mp4", "video/mp4"), 400, "unsupported_format")
        mov = b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00qt  " + os.urandom(100)
        self.assert_rejected(self.post(mov, "clip.mp4"), 400, "unsupported_format")

    # ------------------------------------------------------------------ повреждённые файлы

    def test_corrupt_images_rejected(self):
        cases = {"truncated png": self.png[:len(self.png) // 2], "truncated jpeg": self.jpg[:len(self.jpg) // 2],
                 "png magic only": b"\x89PNG\r\n\x1a\n" + os.urandom(300), "jpeg magic only": JPEG_MAGIC + os.urandom(300),
                 "gif header only": b"GIF89a\x0a\x00\x0a\x00\x00\x00\x00" + b"\x01" * 300,
                 "truncated gif": self.anim_gif[:len(self.anim_gif) * 6 // 10]}
        if self.webp:
            cases["truncated webp"] = self.webp[:len(self.webp) // 2]
        for label, data in cases.items():
            with self.subTest(label):
                self.assert_rejected(self.post(data, "x.bin"), 400, "invalid_file")

    @unittest.skipUnless(FFMPEG and FFPROBE, "нужны ffmpeg и ffprobe")
    def test_corrupt_mp4_rejected(self):
        self.assert_rejected(self.post(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42" + os.urandom(2000), "x.mp4"),
                             400, "invalid_file")
        self.assert_rejected(self.post(self.mp4[:600], "cut.mp4"), 400, "invalid_file")        # обрыв внутри moov
        zeroed = self.mp4[:40] + b"\0" * 400 + self.mp4[440:]                                    # испорчена часть moov
        self.assert_rejected(self.post(zeroed, "zero.mp4"), 400, "invalid_file")

    def test_empty_file_rejected(self):
        self.assert_rejected(self.post(b"", "empty.png"), 400, "invalid_file")

    def test_tiny_file_rejected(self):
        self.assert_rejected(self.post(b"GIF", "tiny.gif"), 400, "unsupported_format")

    # ------------------------------------------------------------------ ограничения содержимого

    def test_pixel_limit(self):
        with limits(max_pixels=1000):
            err = self.assert_rejected(self.post(self.png, "big.png"), 422, "image_too_large")
        self.assertEqual(err["details"]["max_pixels"], 1000)

    def test_animated_png_and_webp_not_supported(self):
        frames = [noise((32, 32)) for _ in range(3)]
        apng = encode(frames[0], "PNG", save_all=True, append_images=frames[1:], duration=100)
        self.assert_rejected(self.post(apng, "a.png"), 422, "animated_image_not_supported")
        if HAS_WEBP:
            awebp = encode(frames[0], "WEBP", save_all=True, append_images=frames[1:], duration=100)
            self.assert_rejected(self.post(awebp, "a.webp"), 422, "animated_image_not_supported")

    # ------------------------------------------------------------------ формат запроса

    def test_missing_file_field(self):
        self.assert_rejected(self.post(self.png, "a.png", "image/png", field="photo"), 422, "missing_file")
        body, ctype = multipart_body([("file", None, None, b"just text")])                 # поле без файла
        self.assert_rejected(self.client.post("/uploads", content=body, headers={"content-type": ctype}),
                             422, "missing_file")
        body, ctype = multipart_body([("note", None, None, b"x")])
        self.assert_rejected(self.client.post("/uploads", content=body, headers={"content-type": ctype}),
                             422, "missing_file")

    def test_not_multipart_rejected(self):
        self.assert_rejected(self.client.post("/uploads", json={"file": "x"}), 400, "invalid_request")
        self.assert_rejected(self.client.post("/uploads", content=self.png, headers={"content-type": "image/png"}),
                             400, "invalid_request")
        self.assert_rejected(self.client.post("/uploads", content=b"x", headers={"content-type": "multipart/form-data"}),
                             400, "invalid_request")

    def test_truncated_multipart_body_leaves_nothing(self):
        body, ctype = multipart_body([("file", "a.png", "image/png", self.png)])
        cut = body[:len(body) - 40]                                                        # нет закрывающей границы
        self.assert_rejected(self.client.post("/uploads", content=cut, headers={"content-type": ctype}),
                             400, "invalid_request")

    def test_duplicate_file_parts_rejected(self):
        body, ctype = multipart_body([("file", "a.png", "image/png", self.png), ("file", "b.png", "image/png", self.png)])
        self.assert_rejected(self.client.post("/uploads", content=body, headers={"content-type": ctype}),
                             400, "invalid_request")

    def test_other_form_fields_ignored(self):
        body, ctype = multipart_body([("note", None, None, b"hello"), ("file", "a.png", "image/png", self.png),
                                      ("tail", None, None, b"x" * 1000)])
        self.assert_ok(self.client.post("/uploads", content=body, headers={"content-type": ctype}), format="png")

    # ------------------------------------------------------------------ безопасность имён и путей

    def test_filename_cannot_escape_upload_dir(self):
        names = ["../../evil.png", "..\\..\\evil.png", "/etc/passwd", "C:\\Windows\\system32\\x.png", "a/b/c.png",
                 "..", ".", "", "x" * 1000 + ".png"]
        for name in names:
            with self.subTest(name[:30]):
                shutil.rmtree(self.uploads, ignore_errors=True)
                body, ctype = multipart_body([("file", name, "image/png", self.png)])
                data = self.assert_ok(self.client.post("/uploads", content=body, headers={"content-type": ctype}))
                shown = data["original_filename"]
                self.assertNotIn("/", shown)
                self.assertNotIn("\\", shown)
                self.assertLessEqual(len(shown), 255)
                self.assertTrue(shown)
                self.assertEqual(self.stored(), [f"{data['upload_id']}.png"])
        self.assertEqual({p.name for p in self.tmp.iterdir()}, {"uploads", "db"}, "ничего не создано вне известных корней")

    def test_control_characters_removed_from_shown_name(self):
        body, ctype = multipart_body([("file", b"a\x07b\x1b[31m\x00c.png", "image/png", self.png)])
        data = self.assert_ok(self.client.post("/uploads", content=body, headers={"content-type": ctype}))
        self.assertTrue(data["original_filename"].isprintable())

    def test_clean_filename_unit(self):
        self.assertEqual(uploads.clean_filename("../../x.png"), "x.png")
        self.assertEqual(uploads.clean_filename("..\\a\\b.png"), "b.png")
        self.assertEqual(uploads.clean_filename("\x00\x07"), "file")
        self.assertEqual(len(uploads.clean_filename("q" * 999)), 255)

    # ------------------------------------------------------------------ ошибки сервера и очистка

    def test_storage_error_returns_500_and_cleans_up(self):
        with mock.patch.object(uploads, "commit", side_effect=OSError("disk full at /srv/secret/path")):
            with self.assertLogs("ascii_api", level="ERROR"):
                resp = self.post(self.png, "a.png")
        self.assert_rejected(resp, 500, "storage_error")
        self.assertNotIn("secret", resp.text)
        self.assertNotIn(str(self.tmp), resp.text)

    def test_unexpected_error_returns_500_without_details_and_cleans_up(self):
        with mock.patch.object(uploads, "inspect_file", side_effect=RuntimeError("boom /srv/secret/path")):
            with self.assertLogs("ascii_api", level="ERROR"):
                resp = self.post(self.png, "a.png")
        self.assert_rejected(resp, 500, "internal_error")
        for leaked in ("boom", "secret", "Traceback", str(self.tmp)):
            self.assertNotIn(leaked, resp.text)

    def test_write_error_during_receive_cleans_up(self):
        real_open = open

        def failing_open(path, mode="r", *a, **kw):
            if str(path).endswith(".partial"):
                f = real_open(path, mode, *a, **kw)
                f.write = mock.Mock(side_effect=OSError("no space left on /srv/secret"))
                return f
            return real_open(path, mode, *a, **kw)

        with mock.patch("api.uploads.open", failing_open, create=True), self.assertLogs("ascii_api", level="ERROR"):
            resp = self.post(self.png, "a.png")
        self.assert_rejected(resp, 500, "storage_error")
        self.assertNotIn("secret", resp.text)

    @unittest.skipUnless(FFMPEG and FFPROBE, "нужны ffmpeg и ffprobe")
    def test_missing_ffmpeg_is_server_error_not_file_error(self):
        with mock.patch.object(uploads.media, "_find_tool", side_effect=MediaError("Не найден ffprobe в /usr/secret")), \
                self.assertLogs("ascii_api", level="ERROR"):
            resp = self.post(self.mp4, "clip.mp4")
        self.assert_rejected(resp, 500, "video_check_unavailable")
        self.assertNotIn("secret", resp.text)

    def test_internal_paths_never_in_responses(self):
        for resp in (self.post(self.png, "a.png"), self.post(b"junk junk junk junk", "a.png"),
                     self.post(self.png[:50], "a.png")):
            self.assertNotIn(str(self.tmp), resp.text)
            self.assertNotIn("uploads", resp.text.replace("original_filename", ""))

    def test_upload_root_created_on_demand_at_configured_path(self):
        nested = self.tmp / "deep" / "er" / "store"
        with TestClient(create_app(replace(self.settings, upload_root=nested))) as client:
            resp = client.post("/uploads", files={"file": ("a.png", self.png, "image/png")})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual([p.suffix for p in nested.iterdir()], [".png"])
        self.assertFalse(self.uploads.exists())

    def test_two_uploads_get_distinct_ids_and_files(self):
        first = self.post(self.png, "same.png").json()
        second = self.post(self.png, "same.png").json()
        self.assertNotEqual(first["upload_id"], second["upload_id"])
        self.assertEqual(len(self.stored()), 2)

    def test_health_still_works_and_openapi_describes_upload(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        spec = self.client.get("/openapi.json").json()
        schema = spec["paths"]["/uploads"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
        self.assertEqual(schema["properties"]["file"]["format"], "binary")


class UploadSettingsTests(unittest.TestCase):
    def test_default_upload_root_is_separate_from_jobs(self):
        s = Settings.from_env({})
        self.assertEqual(s.upload_root.name, "uploads")
        self.assertEqual(s.output_root.name, "jobs")
        self.assertEqual(s.upload_root.parent, s.output_root.parent)

    def test_upload_root_from_environment(self):
        with tempfile.TemporaryDirectory() as d:
            s = Settings.from_env({"ASCII_API_UPLOAD_ROOT": str(Path(d) / "u"), "ASCII_API_OUTPUT_ROOT": str(Path(d) / "j")})
            self.assertEqual(s.upload_root, (Path(d) / "u").resolve())
            self.assertEqual(s.output_root, (Path(d) / "j").resolve())

    def test_upload_and_jobs_roots_must_not_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for up, jobs in ((root / "x", root / "x"), (root / "x" / "u", root / "x"), (root / "x", root / "x" / "j")):
                with self.subTest(up=up.name, jobs=jobs.name), self.assertRaises(SettingsError) as ctx:
                    Settings(output_root=jobs, upload_root=up)
                self.assertIn("ASCII_API_UPLOAD_ROOT", str(ctx.exception))
            with self.assertRaises(SettingsError):
                Settings.from_env({"ASCII_API_UPLOAD_ROOT": str(root / "same"), "ASCII_API_OUTPUT_ROOT": str(root / "same")})

    def test_existing_settings_unchanged(self):
        self.assertEqual(Settings.from_env({"ASCII_API_LOG_LEVEL": "debug"}).log_level, "DEBUG")
        with self.assertRaises(SettingsError):
            Settings.from_env({"ASCII_API_LOG_LEVEL": "loud"})


if __name__ == "__main__":
    unittest.main()
