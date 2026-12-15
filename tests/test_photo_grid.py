"""Фотографии: постоянная сетка независимо от разрешения оригинала.

Standard - 75 колонок, Detailed - 150 колонок (соотношение 2:1), шрифт Consolas Bold 16 px (ячейка 9x19),
строки пропорциональны оригиналу. Эталоны: "примеры для куратора" (исходник 603x450).

Запуск: python -m unittest tests.test_photo_grid -v
Побайтовое сравнение с эталонными PNG выполняется только с настоящим Consolas Bold (Windows).
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image, ImageFont

import engine.glyphs as glyphs_mod
from engine import media, pipeline
from engine.analysis import ImageStats, plan_grid_explained
from engine.config import DETAILED, STANDARD, EngineConfig, config_for_mode
from engine.glyphs import measure_cell

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "примеры для куратора"
PHOTO_COLS = {STANDARD: 75, DETAILED: 150}
SIZES = ((603, 450), (1206, 900), (1800, 1200), (3000, 4000))
FFMPEG = shutil.which("ffmpeg")


def _find_font() -> Path | None:
    for c in (os.environ.get("ASCII_TEST_FONT", ""), r"C:\Windows\Fonts\consolab.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"):
        if c and Path(c).is_file():
            return Path(c)
    return None


FONT = _find_font()
IS_CONSOLAS = bool(FONT) and ImageFont.truetype(str(FONT), 16).getname()[0] == "Consolas"
_old_family = glyphs_mod.EXPECTED_FAMILY


def setUpModule() -> None:
    if FONT:
        glyphs_mod.EXPECTED_FAMILY = ImageFont.truetype(str(FONT), 16).getname()[0]


def tearDownModule() -> None:
    glyphs_mod.EXPECTED_FAMILY = _old_family


def make_cfg(mode: str, out: Path | None = None, **kw) -> EngineConfig:
    return config_for_mode(mode, EngineConfig(font_path=FONT, output_dir=out or Path("unused"), **kw))


class StopPlanning(Exception):
    pass


def planned(photo: Path, mode: str, **cfg_kw):
    """(сетка, размер шрифта, решение), которые pipeline.run выбирает для фото; без отрисовки."""
    seen = []
    real = pipeline.plan_grid_explained

    def spy(*args, **kwargs):
        seen.append(real(*args, **kwargs))
        raise StopPlanning

    with mock.patch.object(pipeline, "plan_grid_explained", spy):
        with unittest.TestCase().assertRaises(StopPlanning):
            pipeline.run(photo, make_cfg(mode, photo.parent / "вывод", **cfg_kw), log=lambda m: None)
    return seen[0]


@unittest.skipUnless(FONT, "нет шрифта")
class PhotoFixedGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="фото сетка "))
        rng = np.random.default_rng(11)
        yy, xx = np.mgrid[0:1500, 0:2000]
        base = 120 + 70 * np.sin(xx / 37.0) * np.cos(yy / 23.0)
        arr = base[..., None] * np.array([1.0, 0.85, 0.7]) + rng.normal(0, 20, (1500, 2000, 3))
        cls.base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))      # одна и та же фотография
        cls.photos = {}
        for w, h in SIZES:
            path = cls.tmp / f"фото{w}x{h}.png"
            cls.base.resize((w, h), Image.Resampling.LANCZOS).save(path)
            cls.photos[(w, h)] = path

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_same_photo_keeps_target_columns_at_every_resolution(self):
        for mode in (STANDARD, DETAILED):
            for size, photo in self.photos.items():
                grid, _, dec = planned(photo, mode)
                self.assertEqual(grid.cols, PHOTO_COLS[mode], (mode, size))
                self.assertEqual(dec.cols_initial, PHOTO_COLS[mode], (mode, size))
                self.assertTrue(dec.photo_grid)

    def test_cell_size_font_and_png_width_are_constant(self):
        cell = measure_cell(FONT, 16)
        for mode in (STANDARD, DETAILED):
            seen = set()
            for size, photo in self.photos.items():
                grid, font_px, _ = planned(photo, mode)
                self.assertEqual(font_px, 16, (mode, size))                     # шрифт не растёт с разрешением
                self.assertEqual((grid.cell_w, grid.cell_h), cell, (mode, size))
                seen.add(grid.out_w)
            self.assertEqual(seen, {PHOTO_COLS[mode] * cell[0]})                # ширина PNG одна и та же
        if IS_CONSOLAS:
            self.assertEqual(cell, (9, 19))

    def test_rows_are_proportional_to_the_source(self):
        for mode in (STANDARD, DETAILED):
            for (w, h), photo in self.photos.items():
                grid, _, _ = planned(photo, mode)
                self.assertEqual(grid.rows, max(1, round(grid.cols * grid.cell_w * h / (w * grid.cell_h))), (mode, w, h))
                self.assertAlmostEqual((grid.cols * grid.cell_w) / (grid.rows * grid.cell_h), w / h,
                                       delta=0.03 * w / h + 0.5 * grid.cell_w / (grid.rows * grid.cell_h))

    def test_standard_and_detailed_stay_different(self):
        for photo in self.photos.values():
            self.assertGreater(planned(photo, DETAILED)[0].cols, planned(photo, STANDARD)[0].cols)

    def test_target_values_are_75_and_150_with_two_to_one_ratio(self):
        self.assertEqual((make_cfg(STANDARD).photo_cols, make_cfg(DETAILED).photo_cols), (75, 150))
        for size, photo in self.photos.items():
            std, _, _ = planned(photo, STANDARD)
            det, _, _ = planned(photo, DETAILED)
            self.assertEqual((std.cols, det.cols), (75, 150), size)
            self.assertEqual(det.cols, 2 * std.cols, size)                      # детализация 2:1
            self.assertEqual(det.out_w, 2 * std.out_w, size)                    # ширина PNG тоже 2:1
            self.assertAlmostEqual(det.rows / std.rows, 2.0, delta=0.1 * 2.0, msg=str(size))

    def test_columns_do_not_depend_on_detail_or_large_width(self):
        # от ширины оригинала зависит только маленькое фото (см. тесты ниже); от детальности - никогда
        for mode in (STANDARD, DETAILED):
            cfg = make_cfg(mode, max_output_pixels=10**9)
            for w, h in ((603, 450), (1206, 900), (6000, 4000)):
                for detail in (0.0, 0.5, 1.0):
                    grid, font_px, _ = plan_grid_explained(ImageStats(w, h, detail, 12.0), cfg, FONT, photo_grid=True)
                    self.assertEqual((grid.cols, font_px), (PHOTO_COLS[mode], 16), (mode, w, h, detail))

    def test_small_photos_are_limited_by_source_width(self):
        # не больше одной колонки на пиксель ширины: маленькие фото не увеличиваются искусственно
        for mode in (STANDARD, DETAILED):
            cfg = make_cfg(mode, max_output_pixels=10**9)
            for w in (20, 40, 74, 75, 76, 100, 149, 150, 151, 200, 500):
                for detail in (0.0, 1.0):
                    grid, font_px, dec = plan_grid_explained(ImageStats(w, w * 3 // 4, detail, 12.0), cfg, FONT,
                                                             photo_grid=True)
                    self.assertEqual(grid.cols, max(8, min(PHOTO_COLS[mode], w)), (mode, w, detail))
                    self.assertLessEqual(grid.cols, w)
                    self.assertEqual(font_px, 16)                          # шрифт постоянный и для маленьких фото
                    if w < PHOTO_COLS[mode]:
                        self.assertIn("ширина оригинала", dec.limiter, (mode, w))
                        self.assertEqual(dec.src_cap, w)

    def test_large_photos_keep_target_columns(self):
        for mode in (STANDARD, DETAILED):
            cfg = make_cfg(mode, max_output_pixels=10**9)
            for w in (PHOTO_COLS[mode], PHOTO_COLS[mode] + 1, 603, 1206, 3000, 6000):
                grid, _, dec = plan_grid_explained(ImageStats(w, w * 2 // 3, 0.5, 12.0), cfg, FONT, photo_grid=True)
                self.assertEqual(grid.cols, PHOTO_COLS[mode], (mode, w))
                self.assertFalse(dec.pixel_limit_applied, (mode, w))

    def test_small_photo_pipeline_keeps_proportions_and_width_cap(self):
        for mode in (STANDARD, DETAILED):
            for w, h in ((100, 80), (60, 120), (75, 60), (149, 100)):
                photo = self.tmp / f"маленькое{w}x{h}.png"
                self.base.resize((w, h), Image.Resampling.LANCZOS).save(photo)
                grid, font_px, _ = planned(photo, mode)
                self.assertEqual(grid.cols, min(PHOTO_COLS[mode], w), (mode, w, h))
                self.assertEqual(font_px, 16)
                self.assertEqual(grid.rows, max(1, round(grid.cols * grid.cell_w * h / (w * grid.cell_h))), (mode, w, h))
        # режимы различаются там, где ширина позволяет: 149 px -> Standard 75 и Detailed 149
        photo = self.tmp / "маленькое149x100.png"
        self.assertEqual((planned(photo, STANDARD)[0].cols, planned(photo, DETAILED)[0].cols), (75, 149))

    def test_output_pixel_limit_still_holds(self):
        for mode in (STANDARD, DETAILED):
            # маленький лимит: сначала уменьшается шрифт, потом число колонок; шрифт никогда не растёт
            for limit in (500_000, 2_000_000, 50_000_000):
                for w, h in ((603, 450), (1000, 20_000)):
                    cfg = make_cfg(mode, max_output_pixels=limit)
                    grid, font_px, dec = plan_grid_explained(ImageStats(w, h, 0.5, 12.0), cfg, FONT, photo_grid=True)
                    self.assertLessEqual(grid.out_pixels, limit, (mode, limit, w, h))
                    self.assertLessEqual(font_px, 16)
                    self.assertLessEqual(grid.cols, PHOTO_COLS[mode])
                    if dec.pixel_limit_applied:
                        self.assertLessEqual(dec.cols_final, dec.cols_initial)
        # лимит по умолчанию (50 МП) на обычных фото сетку не трогает
        grid, _, dec = planned(self.photos[(3000, 4000)], DETAILED)
        self.assertFalse(dec.pixel_limit_applied)

    def test_ceiling_still_applies(self):
        cfg = make_cfg(STANDARD, max_output_pixels=10**9)
        cfg = EngineConfig(**{**cfg.__dict__, "photo_cols": 5000})
        grid, _, _ = plan_grid_explained(ImageStats(6000, 4000, 1.0, 12.0), cfg, FONT, photo_grid=True)
        self.assertEqual(grid.cols, cfg.max_cols)

    def test_reference_source_renders_with_target_grid(self):
        src = REFERENCE_DIR / "исходник.jpg"
        if not src.is_file():
            self.skipTest("нет папки примеры для куратора")
        for mode, name, size in ((STANDARD, "standard.png", (675, 513)), (DETAILED, "detailed.png", (1350, 1007))):
            res = pipeline.run(src, make_cfg(mode, self.tmp / f"эталон-{mode}"), log=lambda m: None)
            self.assertEqual(res.grid.cols, PHOTO_COLS[mode])
            with Image.open(res.output_path) as im:
                self.assertEqual(im.size, (res.grid.out_w, res.grid.out_h))
                if IS_CONSOLAS:
                    self.assertEqual(im.size, size)
            if IS_CONSOLAS:                                                       # побайтово как эталон
                self.assertEqual(res.output_path.read_bytes(), (REFERENCE_DIR / name).read_bytes(), mode)


@unittest.skipUnless(FONT and FFMPEG, "нужны шрифт и ffmpeg")
class VideoAndGifPathsUnchangedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import subprocess
        cls.tmp = Path(tempfile.mkdtemp(prefix="видео не менялось "))
        cls.video = cls.tmp / "видео.mp4"
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=320x180:rate=5:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(cls.video)], check=True, stdin=subprocess.DEVNULL)
        cls.gif = cls.tmp / "гиф.gif"
        frames = [Image.new("RGB", (160, 90), (30 * i, 60, 200 - 30 * i)) for i in range(4)]
        frames[0].save(cls.gif, save_all=True, append_images=frames[1:], duration=100, loop=0)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_true_gif_path_does_not_depend_on_photo_cols(self):
        # путь настоящего GIF (детальность, без fixed_density) фото-настройку не использует
        from dataclasses import replace
        from engine.analysis import plan_grid_explained as plan
        for mode in (STANDARD, DETAILED):
            cfg = make_cfg(mode, max_output_pixels=10**9)
            for w, h in ((320, 180), (603, 450), (1280, 720)):
                st = ImageStats(w, h, 0.5, 12.0)
                base = plan(st, cfg, FONT)
                other = plan(st, replace(cfg, photo_cols=1), FONT)
                self.assertEqual((base[0], base[1]), (other[0], other[1]), (mode, w, h))
        self.assertEqual(plan(ImageStats(603, 450, 0.5, 12.0), make_cfg(STANDARD, max_output_pixels=10**9),
                              FONT)[0].cols, 150)
        self.assertEqual(plan(ImageStats(603, 450, 0.5, 12.0), make_cfg(DETAILED, max_output_pixels=10**9),
                              FONT)[0].cols, 301)

    def test_video_fixed_density_uses_same_grid_as_photos(self):
        from engine.analysis import plan_grid_explained as plan
        for mode, cols in ((STANDARD, 75), (DETAILED, 150)):
            cfg = make_cfg(mode, max_output_pixels=10**9)
            for w, h in ((603, 450), (1280, 720), (3840, 2160)):
                st = ImageStats(w, h, 0.5, 12.0)
                v = plan(st, cfg, FONT, fixed_density=True)
                p = plan(st, cfg, FONT, photo_grid=True)
                self.assertEqual((v[0], v[1]), (p[0], p[1]), (mode, w, h))
                self.assertEqual(v[0].cols, cols)

    def test_video_and_gif_paths_never_use_photo_grid(self):
        calls = []
        real = pipeline.plan_grid_explained

        def spy(*args, **kwargs):
            calls.append((args, kwargs))
            raise StopPlanning

        cases = (
            ("mp4", lambda cfg: media.convert_video(media.probe_video(self.video), cfg, log=lambda m: None)),
            ("анимация", lambda cfg: media.convert_video(media.probe_video(self.video), cfg, animation=True,
                                                       log=lambda m: None)),
            ("настоящий gif", lambda cfg: media.convert_video(media.probe_video(self.video), cfg, to_gif=True,
                                                            log=lambda m: None)),
            ("gif->mp4", lambda cfg: media.convert_gif_to_mp4(self.gif, cfg, lambda m: None)),
        )
        with mock.patch.object(pipeline, "plan_grid_explained", spy):
            for name, call in cases:
                for mode in (STANDARD, DETAILED):
                    with self.assertRaises(StopPlanning):
                        call(make_cfg(mode, self.tmp / "вывод", workers=2))
        self.assertEqual(len(calls), len(cases) * 2)
        for args, kwargs in calls:
            self.assertFalse(kwargs.get("photo_grid") or (len(args) > 4 and args[4]), (args, kwargs))
        # MP4 и GIF->MP4 по-прежнему планируются по плотности режима, настоящий GIF - по детальности
        self.assertEqual([bool(args[3] if len(args) > 3 else kwargs.get("fixed_density")) for args, kwargs in calls],
                         [True, True, True, True, False, False, True, True])
        self.assertIs(real, pipeline.plan_grid_explained)


if __name__ == "__main__":
    unittest.main()
