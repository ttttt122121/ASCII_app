"""Тесты режимов детализации (стандартный / детализированный): python -m unittest discover -s tests -v

Тесты планирования сетки и конфигурации нужны только шрифт; интеграционные (фото, GIF, MP4,
MP4 -> GIF) - ещё FFmpeg/FFprobe. Без них соответствующие тесты пропускаются, а не считаются
пройденными. Шрифт: DejaVu Sans Mono Bold (путь можно задать ASCII_TEST_FONT), ожидаемое имя
семейства подменяется только на время тестов.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image, ImageFont, ImageSequence

import engine.glyphs as glyphs_mod
from engine import media, pipeline
from engine.analysis import ImageStats, plan_grid_explained
from engine.config import DETAILED, STANDARD, EngineConfig, config_for_mode

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def _find_font() -> Path | None:
    for c in (os.environ.get("ASCII_TEST_FONT", ""),
              "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", r"C:\Windows\Fonts\consolab.ttf"):
        if c and Path(c).is_file():
            return Path(c)
    return None


FONT = _find_font()
CAN_RUN = bool(FFMPEG and FFPROBE and FONT)
_old_family = glyphs_mod.EXPECTED_FAMILY


def setUpModule() -> None:
    if FONT:
        glyphs_mod.EXPECTED_FAMILY = ImageFont.truetype(str(FONT), 16).getname()[0]


def tearDownModule() -> None:
    glyphs_mod.EXPECTED_FAMILY = _old_family


def make_cfg(mode: str, out: Path, **kw) -> EngineConfig:
    kw.setdefault("workers", 2)
    return config_for_mode(mode, EngineConfig(font_path=FONT, output_dir=out, **kw))


def grid_from_log(lines: list[str]) -> tuple[int, int]:
    """(колонки, строки) из строки лога 'сетка CxR = ...'."""
    for line in lines:
        m = re.search(r"сетка (\d+)x(\d+) =", line)
        if m:
            return int(m.group(1)), int(m.group(2))
    raise AssertionError("в логе нет строки сетки: " + "\n".join(lines))


# ------------------------------------------------------------------ конфигурация (без шрифта)


class ModeConfigTests(unittest.TestCase):
    def test_standard_keeps_previous_parameters(self):
        cfg = config_for_mode(STANDARD)
        self.assertEqual((cfg.min_cols, cfg.max_cols, cfg.min_src_px_per_cell), (120, 480, 4))
        self.assertEqual(cfg.anim_mp4_max_pixels, 2_100_000)
        self.assertEqual(cfg.anim_gif_max_pixels, 1_000_000)
        self.assertEqual(cfg.anim_gif_memory_budget, 900_000_000)
        self.assertEqual(cfg.max_output_pixels, 50_000_000)
        self.assertFalse(cfg.gif_stream_writer)
        self.assertEqual(cfg, EngineConfig(detail_mode=STANDARD))     # ничего не переопределено

    def test_detailed_parameters(self):
        cfg = config_for_mode(DETAILED)
        self.assertEqual((cfg.min_cols, cfg.max_cols, cfg.min_src_px_per_cell), (180, 720, 2))
        self.assertEqual(cfg.anim_mp4_max_pixels, 8_294_400)
        self.assertTrue(cfg.gif_stream_writer)
        # не затронуто: цвет, свечение, палитра и пр.
        std = config_for_mode(STANDARD)
        for field in ("color_levels", "white_lift", "saturation", "contrast", "brightness", "symbol_gamma",
                      "glow_strength", "glow_sigmas_cells", "glow_weights", "black_percentile", "min_font_px"):
            self.assertEqual(getattr(cfg, field), getattr(std, field), field)

    def test_switching_back_to_standard_resets_detailed_values(self):
        cfg = config_for_mode(STANDARD, base=config_for_mode(DETAILED))
        self.assertEqual(cfg, EngineConfig(detail_mode=STANDARD))

    def test_other_fields_are_preserved_and_unknown_mode_rejected(self):
        base = EngineConfig(output_dir=Path("x"), workers=3)
        cfg = config_for_mode(DETAILED, base)
        self.assertEqual((cfg.output_dir, cfg.workers), (Path("x"), 3))
        with self.assertRaises(ValueError):
            config_for_mode("turbo")


# ------------------------------------------------------------------ планирование сетки (нужен шрифт)


@unittest.skipUnless(FONT, "нет шрифта")
class GridPlanningTests(unittest.TestCase):
    def plan(self, mode, w, h, d, max_pixels=10**9):
        cfg = config_for_mode(mode, EngineConfig(font_path=FONT, max_output_pixels=max_pixels))
        grid, font_px, dec = plan_grid_explained(ImageStats(w, h, d, 12.0), cfg, FONT)
        return grid, font_px, dec

    def test_standard_formula_is_unchanged(self):
        for w, h, d in ((1088, 612, 0.4222), (1088, 612, 0.9), (1920, 1080, 0.1), (300, 200, 1.0), (60, 40, 0.5)):
            grid, _, _ = self.plan(STANDARD, w, h, d)
            expected = max(8, min(round(120 + d * 360), w // 4, 480))
            self.assertEqual(grid.cols, expected, (w, h, d))

    def test_detailed_has_more_columns_and_symbols(self):
        std, _, _ = self.plan(STANDARD, 1088, 612, 0.4222)
        det, _, _ = self.plan(DETAILED, 1088, 612, 0.4222)
        self.assertEqual(std.cols, 272)
        self.assertEqual(det.cols, round(180 + 0.4222 * 540))             # 408
        self.assertGreaterEqual(det.cols / std.cols, 1.45)
        self.assertGreaterEqual((det.cols * det.rows) / (std.cols * std.rows), 2.0)

    def test_every_detail_level_gets_one_and_a_half_times_columns(self):
        for d in (0.0, 0.3, 0.7, 1.0):
            std, _, _ = self.plan(STANDARD, 4000, 3000, d)
            det, _, _ = self.plan(DETAILED, 4000, 3000, d)
            self.assertAlmostEqual(det.cols / std.cols, 1.5, delta=0.02, msg=str(d))

    def test_source_resolution_limits_grid(self):
        for mode, per_cell in ((STANDARD, 4), (DETAILED, 2)):
            grid, _, dec = self.plan(mode, 400, 300, 1.0)
            self.assertEqual(grid.cols, 400 // per_cell, mode)
            self.assertIn("разрешение оригинала", dec.limiter)

    def test_max_columns_limits_grid(self):
        for mode, cap in ((STANDARD, 480), (DETAILED, 720)):
            grid, _, dec = self.plan(mode, 6000, 4000, 1.0)
            self.assertEqual(grid.cols, cap, mode)
            self.assertIn("максимум колонок", dec.limiter)

    def test_output_size_limit_is_respected_and_reported(self):
        grid, font_px, dec = self.plan(DETAILED, 4000, 3000, 1.0, max_pixels=3_000_000)
        self.assertLessEqual(grid.out_pixels, 3_000_000)
        self.assertTrue(dec.pixel_limit_applied)
        self.assertLess(dec.font_px, dec.font_initial)

    def test_output_limit_not_applied_when_not_needed(self):
        _, _, dec = self.plan(STANDARD, 800, 600, 0.5, max_pixels=50_000_000)
        self.assertFalse(dec.pixel_limit_applied)

    def test_detailed_video_frame_fits_4k_limit_and_has_more_symbols(self):
        rng = np.random.default_rng(1)
        first = Image.fromarray(rng.integers(0, 255, (612, 1088, 3), dtype=np.uint8))
        res = {}
        for mode in (STANDARD, DETAILED):
            cfg = make_cfg(mode, Path("unused"))
            _, grid, _, _ = pipeline.plan_animation(first, cfg, cfg.anim_mp4_max_pixels)
            res[mode] = grid
        self.assertLessEqual(res[STANDARD].out_pixels, 2_100_000)
        self.assertLessEqual(res[DETAILED].out_pixels, 8_294_400)
        self.assertGreater(res[DETAILED].cols, 1.8 * res[STANDARD].cols)   # 544 против 272


# ------------------------------------------------------------------ потоковый GIF-кодировщик


class GifStreamWriterTests(unittest.TestCase):
    def frames(self):
        h, w = 64, 96
        cols = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        out = []
        for i in range(8):
            a = np.full((h, w, 3), 10, np.uint8)
            a[10:30, 5 + i * 8:25 + i * 8] = cols[i % 4]
            out.append(a)
        out.insert(3, out[2].copy())
        out.insert(4, out[2].copy())                 # три одинаковых кадра подряд
        return out

    def write(self, path, frames, delays, loop=3):
        w = media._GifStreamWriter(path, 96, 64, loop)
        for a, d in zip(frames, delays):
            w.add(a, media._quantize(Image.fromarray(a)), d)
        w.finish()
        return w

    def test_roundtrip_pixels_durations_loop_and_merging(self):
        frames, delays = self.frames(), [10, 20, 5, 30, 40, 10, 10, 10, 10, 7]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.gif"
            w = self.write(path, frames, delays)
            self.assertEqual((w.frames_in, w.frames_out), (10, 8))
            with Image.open(path) as im:
                self.assertEqual(im.info.get("loop"), 3)
                decoded, durations = [], []
                for f in ImageSequence.Iterator(im):
                    decoded.append(np.asarray(f.convert("RGB")))
                    durations.append(f.info["duration"])
        expected = [frames[i] for i in (0, 1, 2, 5, 6, 7, 8, 9)]
        self.assertEqual(len(decoded), 8)
        for got, want in zip(decoded, expected):
            np.testing.assert_array_equal(got, want)
        self.assertEqual(sum(durations), sum(delays) * 10)           # длительность сохранена
        self.assertEqual(durations[2], 750)                          # 5 + 30 + 40 сотых

    @unittest.skipUnless(FFMPEG, "нет ffmpeg")
    def test_second_decoder_ffmpeg_agrees(self):
        frames, delays = self.frames(), [10] * 10
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.gif"
            self.write(path, frames, delays, loop=None)
            r = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-fps_mode", "passthrough",
                                "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
        self.assertEqual(r.stderr, b"")
        size = 96 * 64 * 3
        self.assertEqual(len(r.stdout) // size, 8)
        first = np.frombuffer(r.stdout[:size], np.uint8).reshape(64, 96, 3)
        np.testing.assert_array_equal(first, frames[0])

    def test_overlong_merged_delay_does_not_overflow(self):
        a = np.zeros((32, 32, 3), np.uint8)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.gif"
            w = media._GifStreamWriter(path, 32, 32, None)
            for _ in range(3):
                w.add(a, media._quantize(Image.fromarray(a)), 30000)    # 3 * 30000 > 65535
            w.finish()
            with Image.open(path) as im:
                total = sum(f.info["duration"] for f in ImageSequence.Iterator(im))
        self.assertEqual(total, 90000 * 10)


# ------------------------------------------------------------------ интеграция


def ff(*args: str) -> None:
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True,
                   stdin=subprocess.DEVNULL, capture_output=True)


def probe(path: Path) -> dict:
    r = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
                       capture_output=True, check=True)
    data = json.loads(r.stdout.decode("utf-8"))
    out = {}
    for s in data["streams"]:
        out[s["codec_type"]] = s
    return out


def textured(w, h, seed, shift=0):
    """Детальное изображение (градиенты и шум): детальность около 1."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 128 + 70 * np.sin((xx + shift) / 5.0) * np.cos(yy / 4.0)
    arr = base[..., None] * np.array([1.0, 0.8, 0.6]) + rng.normal(0, 30, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


@unittest.skipUnless(CAN_RUN, "нужны ffmpeg, ffprobe и шрифт")
class ModesIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="режимы тест "))
        cls.src = cls.tmp / "вход"
        cls.src.mkdir()
        cls.photo = cls.src / "фото.png"
        textured(480, 320, 1).save(cls.photo)
        cls.gif = cls.src / "анимация.gif"
        frames = [textured(400, 300, 10 + i, shift=i * 7) for i in range(6)]
        frames[0].save(cls.gif, save_all=True, append_images=frames[1:], duration=[100, 200, 50, 300, 100, 70], loop=2)
        v = "testsrc2=size=320x180:rate=5:duration=2"
        cls.video = cls.src / "видео звук.mp4"
        ff("-f", "lavfi", "-i", v, "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.video))
        cls.offset = cls.src / "сдвиг.mp4"
        ff("-itsoffset", "1.0", "-i", str(cls.video), "-i", str(cls.video), "-map", "0:v", "-map", "1:a",
           "-c", "copy", str(cls.offset))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def out(self, name):
        return self.tmp / name

    # -- фотографии
    def test_photo_both_modes(self):
        cols = {}
        for mode in (STANDARD, DETAILED):
            log = []
            cfg = make_cfg(mode, self.out("фото-" + mode))
            res = pipeline.run(self.photo, cfg, log=log.append)
            cols[mode] = res.grid.cols
            self.assertTrue(res.output_path.is_file())
            self.assertTrue(any("режим:" in line for line in log))
            self.assertTrue(any("ограничило:" in line for line in log))
        self.assertEqual(cols[STANDARD], 120)               # 480 // 4
        self.assertEqual(cols[DETAILED], 240)               # 480 // 2

    def test_photo_names_do_not_collide_between_modes(self):
        out = self.out("имена")
        a = pipeline.run(self.photo, make_cfg(STANDARD, out), log=lambda m: None).output_path
        b = pipeline.run(self.photo, make_cfg(DETAILED, out), log=lambda m: None).output_path
        self.assertEqual(a.name, "фото_ascii.png")
        self.assertEqual(b.name, "фото_ascii_detailed.png")

    def test_photo_is_deterministic_in_each_mode(self):
        for mode in (STANDARD, DETAILED):
            data = [pipeline.run(self.photo, make_cfg(mode, self.out(f"дет-{mode}-{i}")),
                                 log=lambda m: None).output_path.read_bytes() for i in range(2)]
            self.assertEqual(data[0], data[1], mode)

    # -- GIF
    def gif_info(self, path):
        with Image.open(path) as im:
            durations = []
            for f in ImageSequence.Iterator(im):
                durations.append(f.info["duration"])
            return im.n_frames, durations, im.info.get("loop"), im.size

    def test_gif_always_standard_mode_even_with_detailed_config(self):
        grids = {}
        for mode in (STANDARD, DETAILED):
            log = []
            out = media.convert_gif(self.gif, make_cfg(mode, self.out("гиф-" + mode)), log=log.append)
            n, durations, loop, _ = self.gif_info(out)
            self.assertEqual((n, durations, loop), (6, [100, 200, 50, 300, 100, 70], 2), mode)
            self.assertEqual(out.name, "анимация_ascii.gif", mode)          # без суффикса _detailed
            grids[mode] = grid_from_log(log)
        self.assertEqual(grids[STANDARD][0], 100)                           # 400 // 4
        self.assertEqual(grids[DETAILED], grids[STANDARD])                  # детализированный не применяется

    def test_gif_detailed_is_deterministic_and_decodable_by_ffmpeg(self):
        paths = [media.convert_gif(self.gif, make_cfg(DETAILED, self.out(f"гиф-дет-{i}")), log=lambda m: None)
                 for i in range(2)]
        self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
        r = subprocess.run([FFMPEG, "-v", "error", "-i", str(paths[0]), "-f", "null", "-"], capture_output=True)
        self.assertEqual(r.stderr, b"")
        self.assertEqual(r.returncode, 0)

    def test_gif_standard_is_deterministic(self):
        paths = [media.convert_gif(self.gif, make_cfg(STANDARD, self.out(f"гиф-ст-{i}")), log=lambda m: None)
                 for i in range(2)]
        self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())

    def test_gif_error_removes_temp_files_in_both_modes(self):
        real = media.render_frame
        for mode in (STANDARD, DETAILED):
            out = self.out("гиф-ошибка-" + mode)
            counter, lock = [0], threading.Lock()

            def flaky(*a, **k):
                with lock:
                    counter[0] += 1
                    if counter[0] == 3:
                        raise RuntimeError("сбой кадра")
                return real(*a, **k)

            with mock.patch.object(media, "render_frame", flaky):
                with self.assertRaises(RuntimeError):
                    media.convert_gif(self.gif, make_cfg(mode, out), log=lambda m: None)
            self.assertEqual(list(out.iterdir()), [], mode)

    # -- MP4
    def test_mp4_both_modes_keep_fps_duration_audio(self):
        grids = {}
        src = probe(self.video)
        for mode in (STANDARD, DETAILED):
            log = []
            info = media.probe_video(self.video)
            out = media.convert_video(info, make_cfg(mode, self.out("mp4-" + mode)), keep_audio=True, log=log.append)
            p = probe(out)
            self.assertEqual(p["video"]["nb_frames"], "10", mode)
            self.assertEqual(p["video"]["r_frame_rate"], "5/1", mode)
            self.assertEqual(p["audio"]["codec_name"], "aac", mode)
            self.assertAlmostEqual(float(p["audio"]["duration"]), float(src["audio"]["duration"]), places=1)
            self.assertAlmostEqual(float(p["video"]["duration"]), float(src["video"]["duration"]), places=2)
            grids[mode] = grid_from_log(log)
        self.assertEqual(grids[STANDARD][0], 80)            # 320 // 4
        self.assertEqual(grids[DETAILED][0], 160)           # 320 // 2

    def test_mp4_detailed_keeps_av_offset(self):
        info = media.probe_video(self.offset)
        out = media.convert_video(info, make_cfg(DETAILED, self.out("сдвиг-дет")), keep_audio=True,
                                  log=lambda m: None)
        p = probe(out)
        self.assertAlmostEqual(float(p["video"]["start_time"]), 1.0, places=2)
        self.assertAlmostEqual(float(p["audio"]["start_time"]), 0.0, places=2)
        self.assertEqual(p["video"]["nb_frames"], "10")

    # -- MP4 -> GIF
    def test_mp4_to_gif_both_modes_without_intermediate_mp4(self):
        real_popen = subprocess.Popen
        grids = {}
        for mode in (STANDARD, DETAILED):
            out_dir = self.out("mp4gif-" + mode)
            commands = []

            def spy(cmd, *a, **k):
                commands.append(list(cmd))
                return real_popen(cmd, *a, **k)

            info = media.probe_video(self.video)
            log = []
            with mock.patch.object(subprocess, "Popen", spy):
                out = media.convert_video(info, make_cfg(mode, out_dir), to_gif=True, log=log.append)
            self.assertFalse(any("libx264" in c for cmd in commands for c in cmd), mode)   # кодировщика MP4 нет
            self.assertEqual(sorted(p.suffix for p in out_dir.iterdir()), [".gif"], mode)   # в output только GIF
            n, durations, loop, _ = self.gif_info(out)
            self.assertEqual((n, sum(durations)), (10, 2000), mode)                         # 5 кадров/с * 2 с
            self.assertEqual(out.name, "видео звук_ascii.gif", mode)                        # без _detailed
            grids[mode] = grid_from_log(log)
        self.assertEqual(grids[DETAILED], grids[STANDARD])      # GIF всегда стандартный режим

    def test_mp4_to_gif_error_removes_temp_files(self):
        real = media.render_frame
        counter, lock = [0], threading.Lock()

        def flaky(*a, **k):
            with lock:
                counter[0] += 1
                if counter[0] == 4:
                    raise RuntimeError("сбой кадра")
            return real(*a, **k)

        out = self.out("mp4gif-ошибка")
        info = media.probe_video(self.video)
        with mock.patch.object(media, "render_frame", flaky):
            with self.assertRaises(RuntimeError):
                media.convert_video(info, make_cfg(DETAILED, out), to_gif=True, log=lambda m: None)
        self.assertEqual(list(out.iterdir()), [])


@unittest.skipUnless(CAN_RUN, "нужны ffmpeg, ffprobe и шрифт")
class GifDurationLimitTests(unittest.TestCase):
    """Ограничение GIF 5 секундами (GIF -> GIF и MP4 -> GIF), подтверждение и отмена."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="лимит гиф "))
        cls.long_video = cls.tmp / "длинное видео.mp4"          # 8 с, 15 кадров/с -> GIF по 7 сотых секунды
        ff("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=15:duration=8", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", str(cls.long_video))
        cls.short_video = cls.tmp / "короткое видео.mp4"        # 4 с
        ff("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=4", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", str(cls.short_video))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def gif(self, name, durations):
        frames = [textured(120, 90, 50 + i, shift=i * 9) for i in range(len(durations))]
        path = self.tmp / name
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=3)
        return path

    def durations(self, path):
        with Image.open(path) as im:
            return [f.info["duration"] for f in ImageSequence.Iterator(im)], im.info.get("loop")

    def run_gif(self, src, out_name, confirm=None, mode=STANDARD):
        cfg = make_cfg(mode, self.tmp / out_name)
        return media.convert_gif(src, cfg, log=lambda m: None, confirm=confirm), cfg

    def test_gif_up_to_limit_needs_no_confirmation(self):
        for name, durs in (("короткий.gif", [1000, 2000]), ("ровно пять.gif", [2000, 3000])):
            confirm = mock.Mock(return_value=True)
            out, _ = self.run_gif(self.gif(name, durs), "до-лимита", confirm)
            confirm.assert_not_called()
            self.assertEqual(self.durations(out)[0], durs)

    def test_gif_over_limit_is_confirmed_and_last_frame_trimmed(self):
        plans = []
        out, _ = self.run_gif(self.gif("длинный.gif", [2000, 2000, 3000, 4000]), "сверх-лимита",
                              lambda plan: plans.append(plan) or True)
        self.assertEqual(len(plans), 1)
        self.assertTrue(plans[0].truncated)
        self.assertAlmostEqual(plans[0].source_seconds, 11.0)
        durations, loop = self.durations(out)
        self.assertEqual(durations, [2000, 2000, 1000])         # граница 5 с внутри третьего кадра; четвёртый не обработан
        self.assertEqual(loop, 3)

    def test_gif_cancel_creates_no_files(self):
        out_dir = self.tmp / "отмена-гиф"
        with self.assertRaises(media.ConversionCancelled):
            media.convert_gif(self.gif("отмена.gif", [4000, 4000]), make_cfg(STANDARD, out_dir),
                              log=lambda m: None, confirm=lambda plan: False)
        self.assertFalse(out_dir.exists())

    def test_mp4_to_gif_over_limit_exact_five_seconds_direct_decode(self):
        real_popen = subprocess.Popen
        commands, plans = [], []

        def spy(cmd, *a, **k):
            commands.append(list(cmd))
            return real_popen(cmd, *a, **k)

        info = media.probe_video(self.long_video)
        cfg = make_cfg(DETAILED, self.tmp / "видео-сверх")           # детализированный конфиг игнорируется
        with mock.patch.object(subprocess, "Popen", spy):
            out = media.convert_video(info, cfg, to_gif=True, log=lambda m: None,
                                      confirm=lambda plan: plans.append(plan) or True)
        self.assertEqual(out.name, "длинное видео_ascii.gif")
        self.assertTrue(plans and plans[0].truncated)
        self.assertFalse(any("libx264" in c for cmd in commands for c in cmd))     # промежуточного MP4 нет
        decode = [cmd for cmd in commands if "rawvideo" in cmd][0]
        self.assertEqual(decode[decode.index("-t") + 1], "5.070")                   # декодирование только начала
        durations, loop = self.durations(out)
        self.assertEqual(len(durations), 72)                                        # ceil(500 / 7)
        self.assertEqual(durations[:-1], [70] * 71)
        self.assertEqual(durations[-1], 30)                                         # последний кадр доведён до границы
        self.assertEqual(sum(durations), 5000)

    def test_mp4_to_gif_cancel_creates_no_files_and_short_video_needs_no_confirmation(self):
        out_dir = self.tmp / "видео-отмена"
        with self.assertRaises(media.ConversionCancelled):
            media.convert_video(media.probe_video(self.long_video), make_cfg(STANDARD, out_dir), to_gif=True,
                                log=lambda m: None, confirm=lambda plan: False)
        self.assertFalse(out_dir.exists())

        confirm = mock.Mock(return_value=True)
        out = media.convert_video(media.probe_video(self.short_video), make_cfg(STANDARD, self.tmp / "видео-короткое"),
                                  to_gif=True, log=lambda m: None, confirm=confirm)
        confirm.assert_not_called()
        self.assertEqual(sum(self.durations(out)[0]), 4000)


if __name__ == "__main__":
    unittest.main()
