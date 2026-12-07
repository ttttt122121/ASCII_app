"""Тесты GIF/MP4 на стандартной библиотеке (unittest): python -m unittest discover -s tests -v

Интеграционные тесты нужны FFmpeg/FFprobe в PATH и шрифт для рендеринга. Consolas Bold на
не-Windows системах нет, поэтому тесты берут DejaVu Sans Mono Bold (путь можно задать
переменной ASCII_TEST_FONT) и только на время тестов подменяют ожидаемое имя семейства.
Если FFmpeg или шрифта нет, интеграционные тесты пропускаются, а не считаются пройденными.
"""
from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw, ImageFont

import engine.glyphs as glyphs_mod
from engine import media
from engine.config import EngineConfig

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def _find_test_font() -> Path | None:
    candidates = [os.environ.get("ASCII_TEST_FONT", ""),
                  "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                  r"C:\Windows\Fonts\consolab.ttf"]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    return None


FONT = _find_test_font()
CAN_RUN = bool(FFMPEG and FFPROBE and FONT)
_old_family = glyphs_mod.EXPECTED_FAMILY


def setUpModule() -> None:
    if FONT:
        glyphs_mod.EXPECTED_FAMILY = ImageFont.truetype(str(FONT), 16).getname()[0]


def tearDownModule() -> None:
    glyphs_mod.EXPECTED_FAMILY = _old_family


# ------------------------------------------------------------------ чистые тесты (без FFmpeg)


class PtsScanTests(unittest.TestCase):
    def scan(self, times, durs=None):
        s = media._PtsScan()
        for i, t in enumerate(times):
            s.add(t, durs[i] if durs else 0.0)
        s.finish()
        return s

    def test_cfr_with_bframe_reordering(self):
        times = [i / 25 for i in range(1000)]
        for i in range(0, 996, 4):            # порядок декодирования: 0 3 1 2 ...
            times[i + 1], times[i + 3] = times[i + 3], times[i + 1]
        s = self.scan(times, [0.04] * 1000)
        self.assertTrue(s.reliable)
        self.assertFalse(s.vfr)
        self.assertEqual(s.count, 1000)
        self.assertAlmostEqual(s.span, 40.0, places=6)

    def test_millisecond_timebase_jitter_is_still_cfr(self):
        times = [round(i * 1001 / 30000, 3) for i in range(600)]   # 29.97 fps в мс
        s = self.scan(times)
        self.assertFalse(s.vfr)

    def test_vfr_detected(self):
        t, times = 0.0, []
        rnd = random.Random(1)
        for _ in range(500):
            times.append(t)
            t += rnd.choice([1 / 30, 1 / 30, 2 / 30, 4 / 30])
        self.assertTrue(self.scan(times).vfr)

    def test_late_vfr_segment_after_long_cfr(self):
        times = [i / 30 for i in range(2000)]
        t = times[-1]
        for _ in range(400):
            t += 3 / 30
            times.append(t)
        self.assertTrue(self.scan(times).vfr)    # опорный интервал взят из начала, остаток выявляется

    def test_memory_is_bounded(self):
        s = media._PtsScan()
        for i in range(200_000):
            s.add(i / 30, 1 / 30)
        self.assertLessEqual(len(s._heap), media._PtsScan.WINDOW)
        self.assertIsNone(s._ref)                 # список опорных интервалов освобождён
        s.finish()
        self.assertEqual(s.count, 200_000)

    def test_too_deep_disorder_is_unreliable(self):
        times = [i / 30 for i in range(300)]
        times = times[200:] + times[:200]
        self.assertFalse(self.scan(times).reliable)


class FixedParametersTests(unittest.TestCase):
    @unittest.skipUnless(FONT, "нет шрифта для рендеринга")
    def test_animation_analyzes_only_first_frame(self):
        """Порог чёрного определяется один раз; кадры не вызывают analyze()."""
        from engine import pipeline
        cfg = EngineConfig(font_path=FONT)
        first = Image.new("RGB", (120, 80), (30, 30, 30))
        acfg, grid, glyphs, thr = pipeline.plan_animation(first, cfg, 300_000)
        with mock.patch.object(pipeline, "analyze", side_effect=AssertionError("analyze() на кадр")):
            for shade in (0, 5, 40, 200):
                frame = Image.new("RGB", (120, 80), (shade, shade, shade))
                out = pipeline.render_frame(frame, grid, glyphs, acfg, thr)
                self.assertEqual(out.size, (grid.out_w, grid.out_h))

    @unittest.skipUnless(FONT, "нет шрифта для рендеринга")
    def test_same_black_threshold_keeps_black_black(self):
        from engine import pipeline
        cfg = EngineConfig(font_path=FONT)
        acfg, grid, glyphs, thr = pipeline.plan_animation(Image.new("RGB", (120, 80), (200, 150, 50)), cfg, 300_000)
        out = pipeline.render_frame(Image.new("RGB", (120, 80), (0, 0, 0)), grid, glyphs, acfg, thr)
        self.assertEqual(out.getbbox() or (), ())     # полностью чёрный кадр остаётся чёрным


# ------------------------------------------------------------------ интеграционные тесты


def ff(*args: str) -> None:
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True,
                   stdin=subprocess.DEVNULL, capture_output=True)


def probe(path: Path) -> dict:
    import json
    r = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
                       capture_output=True, check=True)
    data = json.loads(r.stdout.decode("utf-8"))
    out = {"format_duration": float(data["format"]["duration"])}
    for s in data["streams"]:
        out[s["codec_type"]] = s
    return out


@unittest.skipUnless(CAN_RUN, "нужны ffmpeg, ffprobe и шрифт")
class MediaIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # путь с кириллицей и пробелом
        cls.tmp = Path(tempfile.mkdtemp(prefix="тест медиа "))
        cls.src = cls.tmp / "исходники с пробелом"
        cls.src.mkdir()
        cls.cfg = EngineConfig(font_path=FONT, output_dir=cls.tmp / "результат",
                               anim_mp4_max_pixels=300_000, anim_gif_max_pixels=300_000, workers=2)
        v = "testsrc2=size=160x120:rate={}:duration={}"
        cls.cfr = cls.src / "cfr звук.mp4"
        ff("-f", "lavfi", "-i", v.format(25, 2), "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
           "-c:v", "libx264", "-bf", "3", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.cfr))
        cls.silent = cls.src / "без звука.mp4"
        ff("-f", "lavfi", "-i", v.format(30000 / 1001, 2), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cls.silent))
        cls.offset = cls.src / "сдвиг старта.mp4"          # видео стартует на 1 с позже звука
        ff("-itsoffset", "1.0", "-i", str(cls.cfr), "-i", str(cls.cfr), "-map", "0:v", "-map", "1:a",
           "-c", "copy", str(cls.offset))
        cls.vfr = cls.src / "vfr.mp4"
        ff("-f", "lavfi", "-i", v.format(30, 3), "-vf", "select='lt(mod(n,7),4)'", "-fps_mode", "vfr",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cls.vfr))
        cls.longer_audio = cls.src / "звук длиннее.mp4"
        ff("-f", "lavfi", "-i", v.format(25, 2), "-f", "lavfi", "-i", "sine=duration=3",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.longer_audio))
        cls.ac3 = cls.src / "ac3.mp4"
        ff("-f", "lavfi", "-i", v.format(25, 2), "-f", "lavfi", "-i", "sine=duration=2",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "ac3", str(cls.ac3))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def convert(self, path, **kw):
        info = media.probe_video(path)
        out = media.convert_video(info, self.cfg, log=lambda m: None, **kw)
        return info, out

    # -- пробирование
    def test_probe_cfr(self):
        info = media.probe_video(self.cfr)
        self.assertFalse(info.vfr)
        self.assertEqual((info.fps, info.frames), (Fraction(25), 50))
        self.assertTrue(info.has_audio)

    def test_probe_ntsc_rate_is_exact(self):
        info = media.probe_video(self.silent)
        self.assertEqual(info.fps, Fraction(30000, 1001))
        self.assertFalse(info.has_audio)

    def test_probe_vfr_uses_real_span(self):
        info = media.probe_video(self.vfr)
        self.assertTrue(info.vfr)
        self.assertFalse(info.vfr_uncertain)
        self.assertEqual(info.frames, 52)                       # 3 с * 30 fps, 4 из каждых 7 кадров: 52 пакета
        self.assertAlmostEqual(info.duration, info.frames / float(info.fps), places=2)

    def test_scan_timeout_is_not_silent_cfr(self):
        with mock.patch.object(media, "SCAN_TIMEOUT", 1e-6):
            info = media.probe_video(self.cfr)
        self.assertTrue(info.vfr and info.vfr_uncertain)

    # -- декодирование без дублирования кадров
    def test_decoder_does_not_duplicate_on_start_offset(self):
        info = media.probe_video(self.offset)
        with media._Decoder(info, None) as dec:
            count = sum(1 for _ in dec.frames())
        self.assertEqual(count, 50)           # без passthrough FFmpeg добавил бы кадры для заполнения 1 с

    # -- MP4 -> MP4
    def test_mp4_keeps_fps_frames_and_audio(self):
        info, out = self.convert(self.cfr, keep_audio=True)
        p = probe(out)
        self.assertEqual(p["video"]["nb_frames"], "50")
        self.assertEqual(p["video"]["r_frame_rate"], "25/1")
        self.assertEqual(p["video"]["pix_fmt"], "yuv420p")
        self.assertEqual(p["video"]["width"] % 2, 0)
        self.assertEqual(p["video"]["height"] % 2, 0)
        self.assertEqual(p["audio"]["codec_name"], "aac")
        src = probe(self.cfr)
        self.assertAlmostEqual(float(p["audio"]["duration"]), float(src["audio"]["duration"]), places=2)
        self.assertAlmostEqual(float(p["video"]["duration"]), float(src["video"]["duration"]), places=2)

    def test_ntsc_frame_rate_preserved(self):
        _, out = self.convert(self.silent, keep_audio=True)
        p = probe(out)
        self.assertEqual(p["video"]["r_frame_rate"], "30000/1001")
        self.assertNotIn("audio", p)          # нет звука в источнике: дорожка не создаётся

    def test_remove_audio(self):
        _, out = self.convert(self.cfr, keep_audio=False)
        self.assertNotIn("audio", probe(out))

    def test_audio_longer_than_video_keeps_source_timing(self):
        _, out = self.convert(self.longer_audio, keep_audio=True)
        p, s = probe(out), probe(self.longer_audio)
        self.assertAlmostEqual(float(p["audio"]["duration"]), float(s["audio"]["duration"]), places=1)
        self.assertAlmostEqual(float(p["video"]["duration"]), float(s["video"]["duration"]), places=2)

    def test_non_aac_audio_is_reencoded_to_aac(self):
        _, out = self.convert(self.ac3, keep_audio=True)
        self.assertEqual(probe(out)["audio"]["codec_name"], "aac")

    def test_av_offset_is_preserved(self):
        _, out = self.convert(self.offset, keep_audio=True)
        p = probe(out)
        self.assertAlmostEqual(float(p["video"]["start_time"]), 1.0, places=2)
        self.assertAlmostEqual(float(p["audio"]["start_time"]), 0.0, places=2)
        self.assertEqual(p["video"]["nb_frames"], "50")

    def test_vfr_duration_and_frame_count(self):
        info, out = self.convert(self.vfr, keep_audio=False)
        p = probe(out)
        self.assertEqual(int(p["video"]["nb_frames"]), info.frames)
        self.assertAlmostEqual(float(p["video"]["duration"]), info.duration, places=1)

    # -- MP4 -> GIF
    def test_mp4_to_gif_duration(self):
        _, out = self.convert(self.cfr, to_gif=True)
        with Image.open(out) as im:
            total = 0
            for i in range(im.n_frames):
                im.seek(i)
                total += im.info["duration"]
        self.assertEqual(total, 2000)         # 2 с видео -> 2000 мс GIF

    # -- ошибки и временные файлы
    def test_encoder_failure_leaves_no_files(self):
        bad = EngineConfig(font_path=FONT, output_dir=self.tmp / "ошибка", mp4_preset="нет-такого",
                           anim_mp4_max_pixels=300_000)
        info = media.probe_video(self.cfr)
        with self.assertRaises(media.MediaError):
            media.convert_video(info, bad, log=lambda m: None)
        self.assertEqual(list((self.tmp / "ошибка").iterdir()), [])

    def test_missing_ffmpeg_message(self):
        with mock.patch.dict(os.environ, {"PATH": "", "FFMPEG_PATH": "", "FFPROBE_PATH": ""}):
            with mock.patch.object(shutil, "which", return_value=None):
                with self.assertRaises(media.MediaError) as ctx:
                    media.probe_video(self.cfr)
        self.assertIn("ffmpeg.org", str(ctx.exception))
        self.assertIn("PATH", str(ctx.exception))

    # -- GIF
    def make_gif(self):
        frames = []
        for i in range(5):
            im = Image.new("RGBA", (120, 90), (0, 0, 0, 0))             # прозрачный фон
            d = ImageDraw.Draw(im)
            d.ellipse((10 + i * 15, 20, 50 + i * 15, 60), fill=(255, 100 + i * 30, 40, 255))
            frames.append(im)
        path = self.src / "анимация.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=[100, 200, 50, 300, 100],
                       loop=3, disposal=2, transparency=0)
        return path

    def test_gif_durations_loop_and_transparency(self):
        out = media.convert_gif(self.make_gif(), self.cfg, log=lambda m: None)
        with Image.open(out) as im:
            self.assertEqual(im.n_frames, 5)
            self.assertEqual(im.info.get("loop"), 3)
            durations = []
            for i in range(im.n_frames):
                im.seek(i)
                durations.append(im.info["duration"])
            im.seek(0)
            corner = im.convert("RGB").getpixel((0, 0))
        self.assertEqual(durations, [100, 200, 50, 300, 100])
        self.assertEqual(corner, (0, 0, 0))   # прозрачность -> чистый чёрный

    def test_gif_analyzes_first_frame_only(self):
        from engine import pipeline
        real = pipeline.analyze
        with mock.patch.object(pipeline, "analyze", side_effect=real) as spy:
            media.convert_gif(self.make_gif(), self.cfg, log=lambda m: None)
        self.assertEqual(spy.call_count, 1)

    def test_gif_is_deterministic_across_worker_counts(self):
        gif = self.make_gif()
        results = []
        for workers in (1, 3):
            cfg = EngineConfig(font_path=FONT, output_dir=self.tmp / f"w{workers}", anim_gif_max_pixels=300_000,
                               workers=workers)
            results.append(media.convert_gif(gif, cfg, log=lambda m: None).read_bytes())
        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
