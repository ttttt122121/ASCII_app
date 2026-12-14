"""Тесты адаптера ConversionService: маршрутизация, режимы, звук, лимиты, каталоги задач, ошибки.

Запуск: python -m unittest tests.test_service -v   (нужны ffmpeg, ffprobe и шрифт)
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw, ImageFont

import engine.glyphs as glyphs_mod
import engine.service as service_mod
from engine.config import EngineConfig
from engine.service import (InputKind, ResultType, ConversionError, ConversionService)

FFMPEG, FFPROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")
FONT = next((Path(c) for c in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", r"C:\Windows\Fonts\consolab.ttf")
             if Path(c).is_file()), None)
_old_family = glyphs_mod.EXPECTED_FAMILY


def setUpModule():
    if FONT:
        glyphs_mod.EXPECTED_FAMILY = ImageFont.truetype(str(FONT), 16).getname()[0]


def tearDownModule():
    glyphs_mod.EXPECTED_FAMILY = _old_family


def ff(*args):
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True,
                   stdin=subprocess.DEVNULL, capture_output=True)


def probe(path: Path) -> tuple[dict, float]:
    """Потоки по типу (video/audio) и длительность файла."""
    r = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
                       capture_output=True, check=True)
    data = json.loads(r.stdout.decode("utf-8"))
    streams = {}
    for s in data["streams"]:
        streams.setdefault(s["codec_type"], s)
    return streams, float(data["format"]["duration"])


def grid_cols(log: list[str]) -> int:
    for line in log:
        m = re.search(r"сетка (\d+)x", line)
        if m:
            return int(m.group(1))
    raise AssertionError("в логе нет строки сетки: " + "\n".join(log))


def gradient(size, shift=0) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size)
    draw = ImageDraw.Draw(img)
    for x in range(w):
        draw.line([(x, 0), (x, h)], fill=((x * 3 + shift) % 256, (h - x) % 256, (x + h) % 256))
    return img


@unittest.skipUnless(FFMPEG and FFPROBE and FONT, "нужны ffmpeg, ffprobe и шрифт")
class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="сервис "))

        cls.photo = cls.tmp / "photo.png"
        gradient((160, 120)).save(cls.photo)

        cls.static_gif = cls.tmp / "static.gif"
        gradient((64, 48)).save(cls.static_gif)

        cls.anim_gif = cls.tmp / "anim.gif"
        frames = [gradient((64, 48), shift=i * 40) for i in range(4)]
        frames[0].save(cls.anim_gif, save_all=True, append_images=frames[1:], duration=100, loop=0)

        cls.long_gif = cls.tmp / "long.gif"               # 60 * 100 мс = 6 с
        long_frames = [gradient((48, 36), shift=i * 10) for i in range(60)]
        long_frames[0].save(cls.long_gif, save_all=True, append_images=long_frames[1:], duration=100, loop=0)

        cls.video = cls.tmp / "clip.mp4"                  # 2 с, 10 кадров/с, есть звук
        ff("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=2",
           "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.video))

        cls.exact_30 = cls.tmp / "exact30.mp4"            # ровно 30 с, 2 кадра/с
        ff("-f", "lavfi", "-i", "testsrc2=size=128x96:rate=2:duration=30",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cls.exact_30))

        cls.over_30 = cls.tmp / "over30.mp4"              # 30.2 с, 5 кадров/с
        ff("-f", "lavfi", "-i", "testsrc2=size=128x96:rate=5:duration=30.2",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cls.over_30))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.root = self.tmp / "jobs" / self._testMethodName
        self.log: list[str] = []

    # ------------------------------------------------------------------ helpers

    def service(self, root: Path | None = None, **base) -> ConversionService:
        base.setdefault("font_path", FONT)
        cfg = EngineConfig(workers=2, **base)
        return ConversionService(root or self.root, cfg, self.log.append)

    def assert_no_jobs(self):
        """После ошибки в корне не остаётся ни одной директории задачи."""
        if self.root.exists():
            self.assertEqual([p.name for p in self.root.iterdir()], [])

    def assert_error(self, code: str, fn):
        with self.assertRaises(ConversionError) as ctx:
            fn()
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    # ------------------------------------------------------------------ маршрутизация

    def test_photo_routes_to_png_in_both_modes(self):
        svc = self.service()

        std = svc.convert(self.photo)
        self.assertIs(std.result_type, ResultType.PNG)
        self.assertIs(std.input_kind, InputKind.PHOTO)
        self.assertEqual(std.mode, "standard")
        self.assertEqual(std.output_path.name, "photo_ascii.png")
        self.assertTrue(std.output_path.is_file())
        self.assertEqual(std.job_dir, self.root / std.job_id)
        self.assertIn(std.output_path, list(std.job_dir.iterdir()))
        with Image.open(std.output_path) as img:
            self.assertEqual((img.width, img.height), (std.metadata["width"], std.metadata["height"]))
        self.assertIsNone(std.metadata["glyph_stats_path"])      # CSV адаптер отключает
        self.assertEqual([p.name for p in std.job_dir.iterdir()], [std.output_path.name])

        det = svc.convert(self.photo, mode="detailed")
        self.assertIs(det.result_type, ResultType.PNG)
        self.assertEqual(det.mode, "detailed")
        self.assertEqual(det.output_path.name, "photo_ascii_detailed.png")
        self.assertGreaterEqual(det.metadata["cols"], std.metadata["cols"])
        self.assertNotEqual(std.job_id, det.job_id)
        self.assertNotEqual(std.job_dir, det.job_dir)

    def test_static_gif_routes_to_png_in_both_modes(self):
        svc = self.service()
        std = svc.convert(self.static_gif)
        self.assertIs(std.input_kind, InputKind.STATIC_GIF)
        self.assertIs(std.result_type, ResultType.PNG)
        self.assertEqual(std.mode, "standard")
        self.assertEqual(std.output_path.name, "static_ascii.png")
        self.assertTrue(std.output_path.is_file())

        det = svc.convert(self.static_gif, mode="detailed")
        self.assertIs(det.result_type, ResultType.PNG)
        self.assertEqual(det.mode, "detailed")
        self.assertEqual(det.output_path.name, "static_ascii_detailed.png")
        self.assertGreaterEqual(det.metadata["cols"], std.metadata["cols"])

    def test_animated_gif_routes_to_mp4_without_audio(self):
        res = self.service().convert(self.anim_gif)
        self.assertIs(res.input_kind, InputKind.ANIMATED_GIF)
        self.assertIs(res.result_type, ResultType.MP4)
        self.assertEqual(res.mode, "standard")
        self.assertEqual(res.output_path.name, "anim_ascii_anim.mp4")
        streams, duration = probe(res.output_path)
        self.assertEqual(streams["video"]["codec_name"], "h264")
        self.assertNotIn("audio", streams)
        self.assertAlmostEqual(duration, 0.4, places=2)
        self.assertAlmostEqual(res.metadata["source_seconds"], 0.4, places=2)   # и для короткого GIF
        self.assertFalse(res.metadata["truncated"])
        self.assertEqual(res.metadata["max_seconds"], 5.0)
        self.assertFalse(res.metadata["audio"])

    def test_animated_gif_supports_both_modes(self):
        std_log, det_log = [], []
        std = ConversionService(self.root, EngineConfig(font_path=FONT, workers=2), std_log.append) \
            .convert(self.anim_gif, mode="standard")
        det = ConversionService(self.root, EngineConfig(font_path=FONT, workers=2), det_log.append) \
            .convert(self.anim_gif, mode="detailed")
        self.assertEqual((std.mode, det.mode), ("standard", "detailed"))
        self.assertEqual(std.output_path.name, "anim_ascii_anim.mp4")
        self.assertEqual(det.output_path.name, "anim_ascii_detailed_anim.mp4")
        self.assertEqual(grid_cols(std_log), 64 // 4)                            # 16 колонок
        self.assertEqual(grid_cols(det_log), 64 // 2)                            # 32 колонки

    def test_mp4_routes_to_mp4_standard_detailed_and_audio_switch(self):
        std_log, det_log = [], []

        std = ConversionService(self.root, EngineConfig(font_path=FONT, workers=2), std_log.append) \
            .convert(self.video, mode="standard", keep_audio=True)
        self.assertIs(std.input_kind, InputKind.VIDEO)
        self.assertIs(std.result_type, ResultType.MP4)
        self.assertEqual(std.mode, "standard")
        self.assertEqual(std.output_path.name, "clip_ascii.mp4")
        streams, duration = probe(std.output_path)
        self.assertEqual(streams["audio"]["codec_name"], "aac")
        self.assertEqual(streams["video"]["nb_frames"], "20")
        self.assertAlmostEqual(duration, 2.0, places=1)
        self.assertTrue(std.metadata["source_had_audio"])
        self.assertTrue(std.metadata["audio"])
        self.assertAlmostEqual(std.metadata["duration_seconds"], 2.0, places=1)
        self.assertEqual(std.metadata["fps"], 10.0)

        det = ConversionService(self.root, EngineConfig(font_path=FONT, workers=2), det_log.append) \
            .convert(self.video, mode="detailed", keep_audio=False)
        self.assertEqual(det.mode, "detailed")
        self.assertEqual(det.output_path.name, "clip_ascii_detailed.mp4")
        self.assertNotIn("audio", probe(det.output_path)[0])
        self.assertTrue(det.metadata["source_had_audio"])
        self.assertFalse(det.metadata["audio"])
        # detailed действительно применён: сетка шире, чем в standard
        self.assertGreater(grid_cols(det_log), grid_cols(std_log))

    # ------------------------------------------------------------------ лимиты и подтверждение

    def test_animated_gif_over_five_seconds_requires_confirmation(self):
        svc = self.service()

        err = self.assert_error("truncation_required", lambda: svc.convert(self.long_gif))
        self.assertAlmostEqual(err.details["source_seconds"], 6.0, places=1)
        self.assertEqual(err.details["limit_seconds"], 5.0)
        self.assert_no_jobs()                                   # до обработки ничего не создано

        res = svc.convert(self.long_gif, allow_truncation=True)
        self.assertEqual(res.output_path.name, "long_ascii_anim.mp4")
        self.assertTrue(res.metadata["truncated"])
        self.assertAlmostEqual(res.metadata["source_seconds"], 6.0, places=1)
        streams, duration = probe(res.output_path)
        self.assertNotIn("audio", streams)
        self.assertLessEqual(duration, 5.0 + 0.05)
        self.assertLessEqual(int(streams["video"]["nb_frames"]), 50)    # floor(5 с * 10 кадров/с)

    def test_exactly_thirty_seconds_is_accepted(self):
        res = self.service().convert(self.exact_30)
        self.assertIs(res.result_type, ResultType.MP4)
        self.assertEqual(res.output_path.name, "exact30_ascii.mp4")
        self.assertTrue(res.output_path.is_file())
        self.assertAlmostEqual(res.metadata["duration_seconds"], 30.0, places=2)
        self.assertLessEqual(res.metadata["duration_seconds"], 30.0)
        streams, duration = probe(res.output_path)
        self.assertNotIn("audio", streams)
        self.assertEqual(streams["video"]["nb_frames"], "60")
        self.assertAlmostEqual(duration, 30.0, places=2)

    def test_slightly_over_thirty_seconds_rejected_before_conversion(self):
        svc = self.service()
        err = self.assert_error("video_too_long", lambda: svc.convert(self.over_30))
        self.assertAlmostEqual(err.details["duration_seconds"], 30.2, places=2)
        self.assertEqual(err.details["max_seconds"], 30.0)
        self.assert_no_jobs()

    # ------------------------------------------------------------------ каталоги задач

    def test_each_call_gets_own_directory_and_job_id_is_honoured(self):
        svc = self.service()
        first = svc.convert(self.photo)
        second = svc.convert(self.photo, job_id="fixed-job")
        self.assertEqual(first.job_id, first.job_dir.name)
        self.assertEqual(second.job_id, "fixed-job")
        self.assertEqual(second.job_dir, self.root / "fixed-job")
        self.assertNotEqual(first.job_dir, second.job_dir)
        for res in (first, second):
            self.assertTrue(res.output_path.is_file())
            self.assertEqual(res.output_path.parent, res.job_dir)
            self.assertEqual(res.job_dir.resolve().parent, self.root.resolve())

    def test_invalid_job_id_is_rejected_and_stays_inside_root(self):
        svc = self.service()
        for bad_id in ("..", ".", "../escape", "nested/child", "nested\\child",
                       str(self.tmp / "absolute"), r"C:\evil"):
            with self.subTest(job_id=bad_id):
                err = self.assert_error("invalid_job_id", lambda jid=bad_id: svc.convert(self.photo, job_id=jid))
                self.assertEqual(err.details["job_id"], bad_id)
        self.assertFalse(self.root.exists())
        self.assertFalse((self.tmp / "absolute").exists())

    def test_repeated_job_id_is_rejected_and_keeps_existing_result(self):
        svc = self.service()
        first = svc.convert(self.photo, job_id="same")
        before = first.output_path.read_bytes()
        names_before = sorted(p.name for p in self.root.iterdir())

        err = self.assert_error("io_error", lambda: svc.convert(self.photo, job_id="same"))
        self.assertEqual(err.details["job_id"], "same")
        self.assertEqual(first.output_path.read_bytes(), before)       # старый результат не тронут
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), names_before)

    # ------------------------------------------------------------------ ошибки

    def test_input_validation_errors_create_no_directories(self):
        svc = self.service()
        self.assert_error("file_not_found", lambda: svc.convert(self.tmp / "missing.jpg"))

        bad = self.tmp / "note.txt"
        bad.write_text("x")
        self.addCleanup(bad.unlink)
        self.assert_error("unsupported_format", lambda: svc.convert(bad))
        self.assert_error("invalid_mode", lambda: svc.convert(self.photo, mode="turbo"))
        self.assertFalse(self.root.exists())

    def test_unreadable_photo_becomes_invalid_image_and_cleans_job_dir(self):
        broken = self.tmp / "broken.png"
        broken.write_bytes(b"not an image")
        self.addCleanup(broken.unlink)
        err = self.assert_error("invalid_image", lambda: self.service().convert(broken))
        self.assertIn("повреждён", str(err))
        self.assert_no_jobs()

    def test_missing_font_becomes_font_error_and_cleans_job_dir(self):
        svc = self.service(font_path=self.tmp / "nofont.ttf")
        self.assert_error("font_error", lambda: svc.convert(self.photo))
        self.assert_no_jobs()

    def test_keyboard_interrupt_is_not_wrapped_and_cleans_job_dir(self):
        svc = self.service()
        with mock.patch.object(service_mod, "run", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                svc.convert(self.photo)
        self.assert_no_jobs()


if __name__ == "__main__":
    unittest.main()
