"""Единая плотность ASCII-детализации для фото, MP4 и GIF-анимаций.

Утверждённые правила: Standard - 4 px исходника на символ, потолок 480 колонок; Detailed - 2 px на символ,
потолок 720 колонок. Для фото расчёт прежний (детальность + те же границы), для MP4 и GIF->MP4 колонки
задаются плотностью режима: ширина кадра // px_на_символ, но не больше потолка.

Запуск: python -m unittest tests.test_animation_density -v   (планирование - только шрифт;
интеграционные тесты - ещё ffmpeg и ffprobe)
"""
from __future__ import annotations

import json
import os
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

PPC = {STANDARD: 4, DETAILED: 2}              # утверждённая плотность: px исходника на символ
CEILING = {STANDARD: 480, DETAILED: 720}      # утверждённый потолок колонок
SOURCES = ((320, 180), (480, 480), (603, 450), (1280, 720))
NO_LIMIT = 10**12                              # лимит размера кадра, который заведомо не срабатывает


def setUpModule() -> None:
    if FONT:
        glyphs_mod.EXPECTED_FAMILY = ImageFont.truetype(str(FONT), 16).getname()[0]


def tearDownModule() -> None:
    glyphs_mod.EXPECTED_FAMILY = _old_family


def make_cfg(mode: str, out: Path | None = None, **kw) -> EngineConfig:
    kw.setdefault("workers", 2)
    return config_for_mode(mode, EngineConfig(font_path=FONT, output_dir=out or Path("unused"), **kw))


def grid_cols(lines: list[str]) -> int:
    for line in lines:
        m = re.search(r"сетка (\d+)x", line)
        if m:
            return int(m.group(1))
    raise AssertionError("в логе нет строки сетки: " + "\n".join(lines))


def ff(*args: str) -> None:
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True,
                   stdin=subprocess.DEVNULL, capture_output=True)


def video_stream(path: Path) -> dict:
    r = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", str(path)],
                       capture_output=True, check=True)
    return next(s for s in json.loads(r.stdout.decode("utf-8"))["streams"] if s["codec_type"] == "video")


# ------------------------------------------------------------------ планирование сетки (нужен шрифт)


@unittest.skipUnless(FONT, "нет шрифта")
class DensityPlanningTests(unittest.TestCase):
    def stats(self, w, h, detail=0.5):
        return ImageStats(w, h, detail, 12.0)

    def plan_density(self, mode, w, h, max_pixels=NO_LIMIT):
        """Только правило плотности и потолок: лимит размера кадра отключён."""
        cfg = make_cfg(mode, max_output_pixels=max_pixels)
        return plan_grid_explained(self.stats(w, h), cfg, FONT, fixed_density=True)

    def plan_animation(self, mode, w, h):
        """Как в движке для MP4 и GIF->MP4: по первому кадру, с настоящим лимитом размера кадра."""
        cfg = make_cfg(mode)
        log: list[str] = []
        _, grid, _, _ = pipeline.plan_animation(Image.new("RGB", (w, h), (90, 120, 150)), cfg,
                                                cfg.anim_mp4_max_pixels, log.append, fixed_density=True)
        return grid, log

    def test_density_is_exact_until_ceiling(self):
        for w, h in SOURCES:
            for mode in (STANDARD, DETAILED):
                grid, _, _ = self.plan_density(mode, w, h)
                self.assertEqual(grid.cols, min(w // PPC[mode], CEILING[mode]), (mode, w, h))

    def test_approved_values_for_reference_source(self):
        std, _, _ = self.plan_density(STANDARD, 603, 450)
        det, _, _ = self.plan_density(DETAILED, 603, 450)
        self.assertEqual((std.cols, det.cols), (150, 301))

    def test_density_does_not_depend_on_frame_content(self):
        for mode in (STANDARD, DETAILED):
            cols = {plan_grid_explained(self.stats(480, 360, d), make_cfg(mode, max_output_pixels=NO_LIMIT),
                                        FONT, fixed_density=True)[0].cols for d in (0.0, 0.3, 0.7, 1.0)}
            self.assertEqual(cols, {480 // PPC[mode]}, mode)

    def test_standard_and_detailed_differ_for_every_source(self):
        for w, h in SOURCES:
            std, _, _ = self.plan_density(STANDARD, w, h)
            det, _, _ = self.plan_density(DETAILED, w, h)
            self.assertGreater(det.cols, std.cols, (w, h))

    def test_standard_never_exceeds_480_and_detailed_never_exceeds_720(self):
        for w in (1280, 1920, 2560, 3840, 6000, 10_000):
            for mode in (STANDARD, DETAILED):
                grid, _, dec = self.plan_density(mode, w, w * 9 // 16)
                self.assertLessEqual(grid.cols, CEILING[mode], (mode, w))
                if w // PPC[mode] >= CEILING[mode]:
                    self.assertEqual(grid.cols, CEILING[mode], (mode, w))         # ровно потолок
                    self.assertIn("максимум колонок", dec.limiter)
                animated, _ = self.plan_animation(mode, min(w, 1920), min(w, 1920) * 9 // 16)
                self.assertLessEqual(animated.cols, CEILING[mode], (mode, w))     # и с лимитом размера кадра

    def test_ceiling_stops_density_growth(self):
        for mode in (STANDARD, DETAILED):
            big = self.plan_density(mode, 6000, 3375)[0]
            bigger = self.plan_density(mode, 12_000, 6750)[0]
            self.assertEqual(big.cols, bigger.cols)                                # выше потолка плотность не растёт
            self.assertGreater(12_000 / bigger.cols, PPC[mode])

    def test_real_frame_limit_keeps_density_for_small_sources(self):
        # 320x180, 480x480 и 603x450 укладываются в лимит размера кадра MP4: плотность ровно утверждённая
        for w, h in SOURCES[:3]:
            for mode in (STANDARD, DETAILED):
                grid, log = self.plan_animation(mode, w, h)
                self.assertEqual(grid.cols, w // PPC[mode], (mode, w, h))
                self.assertLessEqual(grid.out_pixels, make_cfg(mode).anim_mp4_max_pixels)

    def test_frame_limit_at_1280x720_is_reported_not_silent(self):
        # Существующий лимит кадра (anim_mp4_max_pixels) может не дать достичь w // px_на_символ: тогда
        # число колонок меньше целевого, и это обязательно видно в логе планирования.
        for mode in (STANDARD, DETAILED):
            cfg = make_cfg(mode)
            grid, log = self.plan_animation(mode, 1280, 720)
            target = min(1280 // PPC[mode], CEILING[mode])
            self.assertLessEqual(grid.cols, target)
            self.assertLessEqual(grid.out_pixels, cfg.anim_mp4_max_pixels)
            if grid.cols < target:
                self.assertTrue(any(f"колонок {target} -> {grid.cols}" in line for line in log), "\n".join(log))

    def test_default_planning_is_photo_planning(self):
        # fixed_density по умолчанию выключен: фото и обычный вызов считаются по-прежнему
        for mode in (STANDARD, DETAILED):
            for d in (0.0, 0.25, 0.5, 1.0):
                cfg = make_cfg(mode, max_output_pixels=50_000_000)
                st = self.stats(603, 450, d)
                implicit = plan_grid_explained(st, cfg, FONT)
                explicit = plan_grid_explained(st, cfg, FONT, fixed_density=False)
                self.assertEqual(implicit[:2], explicit[:2])
                expected = max(8, min(round(cfg.min_cols + d * (cfg.max_cols - cfg.min_cols)), 603 // PPC[mode],
                                      CEILING[mode]))
                self.assertEqual(implicit[0].cols, expected, (mode, d))

    def test_photo_603x450_is_unchanged_in_both_modes(self):
        # эталон: Standard 150 колонок (~4 px на символ), Detailed 301 колонка (~2 px на символ)
        for mode, cols in ((STANDARD, 150), (DETAILED, 301)):
            grid, _, dec = plan_grid_explained(self.stats(603, 450, 0.5),
                                               make_cfg(mode, max_output_pixels=50_000_000), FONT)
            self.assertEqual(grid.cols, cols, mode)
            self.assertEqual(dec.cols_initial, cols, mode)
            self.assertFalse(dec.pixel_limit_applied, mode)
            self.assertEqual(grid.cell_w * grid.cols >= 603, True)

    def test_photo_pipeline_does_not_use_fixed_density(self):
        photo = Path(tempfile.mkdtemp(prefix="фото плотность ")) / "p.png"
        self.addCleanup(shutil.rmtree, photo.parent, ignore_errors=True)
        Image.new("RGB", (603, 450), (80, 120, 160)).save(photo)
        calls = []

        def spy(*args, **kwargs):
            calls.append((args, kwargs))
            raise RuntimeError("стоп: нужен только вызов планировщика")

        with mock.patch.object(pipeline, "plan_grid_explained", spy):
            for mode in (STANDARD, DETAILED):
                with self.assertRaises(RuntimeError):
                    pipeline.run(photo, make_cfg(mode, photo.parent / mode), log=lambda m: None)
        self.assertEqual(len(calls), 2)
        for args, kwargs in calls:
            self.assertEqual(len(args), 3)                  # (stats, cfg, font): без fixed_density
            self.assertNotIn("fixed_density", kwargs)


# ------------------------------------------------------------------ MP4 и GIF -> MP4 (нужны ffmpeg и шрифт)


class FrameSpy:
    """Подмена media.render_frame: запоминает сетку, порог чёрного и размер каждого кадра."""

    def __init__(self):
        self.real = media.render_frame
        self.calls: list[tuple] = []

    def __call__(self, img, grid, glyphs, cfg, black_threshold):
        out = self.real(img, grid, glyphs, cfg, black_threshold)
        self.calls.append((grid, black_threshold, out.size))
        return out


def planned_with_fixed_density(spy: mock.MagicMock) -> list[bool]:
    return [bool(call.kwargs.get("fixed_density")) for call in spy.call_args_list]


@unittest.skipUnless(CAN_RUN, "нужны ffmpeg, ffprobe и шрифт")
class AnimationDensityIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="плотность "))
        cls.video = cls.tmp / "видео.mp4"                      # 320x180, 10 кадров/с, 2 с, кадры меняются
        ff("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10:duration=2",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cls.video))
        cls.gif = cls.tmp / "анимация.gif"                     # 160x90, 6 кадров по 100 мс, содержимое меняется
        frames = []
        for i in range(6):
            img = Image.new("RGB", (160, 90), (20 * i, 40, 200 - 25 * i))
            ImageDraw.Draw(img).rectangle([10 + i * 20, 10, 40 + i * 20, 70], fill=(255, 255 - 40 * i, 0))
            frames.append(img)
        frames[0].save(cls.gif, save_all=True, append_images=frames[1:], duration=100, loop=0)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_video(self, mode, name, animation=False):
        spy = FrameSpy()
        log: list[str] = []
        with mock.patch.object(media, "render_frame", spy):
            out = media.convert_video(media.probe_video(self.video), make_cfg(mode, self.tmp / name),
                                      animation=animation, log=log.append)
        return out, spy, log

    def run_gif(self, mode, name):
        spy = FrameSpy()
        log: list[str] = []
        with mock.patch.object(media, "render_frame", spy):
            out = media.convert_gif_to_mp4(self.gif, make_cfg(mode, self.tmp / name), log.append)
        return out, spy, log

    def assert_constant_grid(self, spy: FrameSpy, frames: int, cols: int):
        self.assertEqual(len(spy.calls), frames)
        first_grid, first_thr, first_size = spy.calls[0]
        for grid, thr, size in spy.calls:
            self.assertEqual(grid, first_grid)                 # одна и та же сетка на всех кадрах
            self.assertEqual(thr, first_thr)                   # и один порог чёрного
            self.assertEqual(size, first_size)                 # поэтому размер кадра постоянный
        self.assertEqual(first_grid.cols, cols)
        self.assertEqual(first_size, (first_grid.out_w, first_grid.out_h))

    def test_mp4_modes_give_different_grids_with_approved_density(self):
        for animation in (False, True):
            grids = {}
            for mode in (STANDARD, DETAILED):
                out, spy, log = self.run_video(mode, f"mp4-{mode}-{animation}", animation)
                self.assert_constant_grid(spy, 20, 320 // PPC[mode])
                self.assertEqual(grid_cols(log), 320 // PPC[mode])
                stream = video_stream(out)
                self.assertEqual(stream["nb_frames"], "20")
                grid = spy.calls[0][0]
                self.assertIn(int(stream["width"]), (grid.out_w, grid.out_w + 1))   # чётные размеры добиваются
                grids[mode] = grid
            self.assertEqual((grids[STANDARD].cols, grids[DETAILED].cols), (80, 160))
            self.assertGreater(grids[DETAILED].cols * grids[DETAILED].rows,
                               3 * grids[STANDARD].cols * grids[STANDARD].rows)

    def test_mp4_output_names_keep_mode_suffix(self):
        self.assertEqual(self.run_video(STANDARD, "имена-1")[0].name, "видео_ascii.mp4")
        self.assertEqual(self.run_video(DETAILED, "имена-2")[0].name, "видео_ascii_detailed.mp4")
        self.assertEqual(self.run_video(STANDARD, "имена-3", True)[0].name, "видео_ascii_anim.mp4")
        self.assertEqual(self.run_video(DETAILED, "имена-4", True)[0].name, "видео_ascii_detailed_anim.mp4")

    def test_gif_animation_supports_both_modes(self):
        grids = {}
        for mode in (STANDARD, DETAILED):
            out, spy, log = self.run_gif(mode, f"gif-{mode}")
            self.assert_constant_grid(spy, 6, 160 // PPC[mode])
            self.assertEqual(grid_cols(log), 160 // PPC[mode])
            stream = video_stream(out)
            self.assertEqual((stream["codec_name"], stream["nb_frames"]), ("h264", "6"))
            grids[mode] = spy.calls[0][0]
        self.assertEqual((grids[STANDARD].cols, grids[DETAILED].cols), (40, 80))
        self.assertEqual(self.run_gif(STANDARD, "gif-имя-1")[0].name, "анимация_ascii_anim.mp4")
        self.assertEqual(self.run_gif(DETAILED, "gif-имя-2")[0].name, "анимация_ascii_detailed_anim.mp4")

    def test_mp4_and_gif_to_mp4_use_fixed_density_planning(self):
        real = media.plan_animation
        spy = mock.MagicMock(side_effect=real)
        with mock.patch.object(media, "plan_animation", spy):
            media.convert_video(media.probe_video(self.video), make_cfg(DETAILED, self.tmp / "п-1"), log=lambda m: None)
            media.convert_video(media.probe_video(self.video), make_cfg(DETAILED, self.tmp / "п-2"), animation=True,
                                log=lambda m: None)
            media.convert_gif_to_mp4(self.gif, make_cfg(DETAILED, self.tmp / "п-3"), lambda m: None)
        self.assertEqual(planned_with_fixed_density(spy), [True, True, True])

    def test_real_gif_path_is_unchanged(self):
        # MP4 -> настоящий GIF: прежний путь - всегда Standard и прежнее планирование по детальности
        real = media.plan_animation
        spy = mock.MagicMock(side_effect=real)
        logs = {}
        with mock.patch.object(media, "plan_animation", spy):
            for mode in (STANDARD, DETAILED):
                logs[mode] = []
                out = media.convert_video(media.probe_video(self.video), make_cfg(mode, self.tmp / f"гиф-{mode}"),
                                          to_gif=True, log=logs[mode].append)
                self.assertEqual(out.name, "видео_ascii.gif", mode)
        self.assertEqual(planned_with_fixed_density(spy), [False, False])
        self.assertEqual(grid_cols(logs[DETAILED]), grid_cols(logs[STANDARD]))


# ------------------------------------------------------------------ единый потолок на всех путях


class StopPlanning(Exception):
    """Планирование сетки выполнено и записано; дальше (рендер, кодирование) выполнять не нужно."""


def capture_photo_grid(path: Path, mode: str):
    """Сетка, которую планировщик выбирает для фото (pipeline.run), без отрисовки."""
    seen = []
    real = pipeline.plan_grid_explained

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        seen.append(result[0])
        raise StopPlanning

    with mock.patch.object(pipeline, "plan_grid_explained", spy):
        with unittest.TestCase().assertRaises(StopPlanning):
            pipeline.run(path, make_cfg(mode, path.parent / "вывод"), log=lambda m: None)
    return seen[0]


def capture_media_grid(call, cfg_holder: list):
    """Сетка, которую media планирует для видео/GIF (media.plan_animation), без отрисовки."""
    seen = []
    real = media.plan_animation

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        seen.append(result)
        raise StopPlanning

    with mock.patch.object(media, "plan_animation", spy):
        with unittest.TestCase().assertRaises(StopPlanning):
            call()
    cfg_holder.append(seen[0][0])
    return seen[0][1]


@unittest.skipUnless(CAN_RUN, "нужны ffmpeg, ffprobe и шрифт")
class UnifiedCeilingTests(unittest.TestCase):
    """Потолок 480 / 720 колонок действует одинаково: фото, MP4, MP4-анимация, GIF -> MP4, настоящий GIF."""

    HIGH = ((1920, 1080), (3840, 2160))

    @classmethod
    def setUpClass(cls):
        import numpy as np
        cls.tmp = Path(tempfile.mkdtemp(prefix="потолок "))
        rng = np.random.default_rng(5)
        cls.photos, cls.videos, cls.gifs = {}, {}, {}
        for w, h in ((603, 450),) + cls.HIGH:
            photo = cls.tmp / f"фото{w}.png"                 # шум: детальность максимальная, ограничивает только потолок
            Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(photo)
            cls.photos[w] = photo
        for w, h in cls.HIGH:
            video = cls.tmp / f"видео{w}.mp4"
            ff("-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=2:duration=1", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", str(video))
            cls.videos[w] = video
            gif = cls.tmp / f"гиф{w}.gif"
            frames = [Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)) for _ in range(2)]
            frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100, loop=0)
            cls.gifs[w] = gif

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def assert_proportions(self, grid, w, h):
        rows = max(1, round(grid.cols * grid.cell_w * h / (w * grid.cell_h)))
        self.assertEqual(grid.rows, rows, (w, h, grid.cols))               # прежнее правило числа строк

    def test_photos_respect_ceiling_and_keep_proportions(self):
        for w, h in ((603, 450),) + self.HIGH:
            grids = {mode: capture_photo_grid(self.photos[w], mode) for mode in (STANDARD, DETAILED)}
            for mode, grid in grids.items():
                self.assertLessEqual(grid.cols, CEILING[mode], (mode, w))
                self.assert_proportions(grid, w, h)
            self.assertGreater(grids[DETAILED].cols, grids[STANDARD].cols, w)       # режимы остаются разными
        for w, _ in self.HIGH:                                                      # выше потолка плотность не растёт
            self.assertEqual(capture_photo_grid(self.photos[w], STANDARD).cols, 480)
            self.assertEqual(capture_photo_grid(self.photos[w], DETAILED).cols, 720)
        self.assertEqual(capture_photo_grid(self.photos[603], STANDARD).cols, 150)  # эталон
        self.assertEqual(capture_photo_grid(self.photos[603], DETAILED).cols, 301)

    def test_mp4_paths_respect_ceiling_and_frame_limit(self):
        for w, h in self.HIGH:
            for animation in (False, True):
                for mode in (STANDARD, DETAILED):
                    holder: list = []
                    cfg = make_cfg(mode, self.tmp / "вывод-видео")
                    info = media.probe_video(self.videos[w])
                    grid = capture_media_grid(
                        lambda: media.convert_video(info, cfg, animation=animation, log=lambda m: None), holder)
                    case = (mode, w, animation)
                    self.assertLessEqual(grid.cols, CEILING[mode], case)
                    self.assertLessEqual(grid.out_pixels, cfg.anim_mp4_max_pixels, case)   # лимит кадра работает
                    self.assert_proportions(grid, w, h)

    def test_gif_to_mp4_respects_ceiling_and_frame_limit(self):
        for w, h in self.HIGH:
            for mode in (STANDARD, DETAILED):
                holder: list = []
                cfg = make_cfg(mode, self.tmp / "вывод-гиф")
                grid = capture_media_grid(lambda: media.convert_gif_to_mp4(self.gifs[w], cfg, lambda m: None), holder)
                self.assertLessEqual(grid.cols, CEILING[mode], (mode, w))
                self.assertLessEqual(grid.out_pixels, cfg.anim_mp4_max_pixels, (mode, w))
                self.assert_proportions(grid, w, h)

    def test_real_gif_output_respects_ceiling(self):
        for w, h in self.HIGH:
            for mode in (STANDARD, DETAILED):
                holder: list = []
                cfg = make_cfg(mode, self.tmp / "вывод-реальный-гиф")
                info = media.probe_video(self.videos[w])
                grid = capture_media_grid(lambda: media.convert_video(info, cfg, to_gif=True, log=lambda m: None), holder)
                self.assertLessEqual(grid.cols, CEILING[STANDARD], (mode, w))      # настоящий GIF - всегда Standard
                self.assertLessEqual(grid.out_pixels, config_for_mode(STANDARD).anim_gif_max_pixels)
                self.assert_proportions(grid, w, h)

    def test_performance_limits_are_not_changed(self):
        self.assertEqual(config_for_mode(STANDARD).anim_mp4_max_pixels, 2_100_000)
        self.assertEqual(config_for_mode(DETAILED).anim_mp4_max_pixels, 8_294_400)
        self.assertEqual(config_for_mode(STANDARD).max_output_pixels, 50_000_000)
        self.assertEqual((config_for_mode(STANDARD).max_cols, config_for_mode(DETAILED).max_cols), (480, 720))


if __name__ == "__main__":
    unittest.main()
