"""Ограничение кадра GIF-анимаций до 1280 px по большей стороне (Telegram Android показывает анимацию больше
1280 px по любой стороне как обычное видео).

Единый механизм: cfg.gif_max_frame_side -> plan_animation(max_side=...) -> pipeline.output_size/render_frame/fit_output_size.
Действует для MP4 -> GIF-анимация (в том числе Telegram Animation) и GIF -> MP4. Не затрагивает обычное MP4-видео,
фотографии и настоящий GIF. Сетка (колонки, шрифт, глифы) не меняется, поэтому Standard и Detailed остаются разными.

Запуск: python -m unittest tests.test_gif_frame_limit -v   (нужны ffmpeg, ffprobe и шрифт)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw

from engine import media, pipeline
from engine.config import DETAILED, STANDARD, EngineConfig
from engine.service import ConversionService
from tests.test_animation_density import (CAN_RUN, FONT, FFPROBE, FrameSpy, ff, make_cfg,   # noqa: F401
                                          setUpModule, tearDownModule)

LIMIT = 1280


def video_stream(path: Path) -> dict:
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries",
                          "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    video["has_audio"] = any(s["codec_type"] == "audio" for s in data["streams"])
    video["duration"] = float(data["format"]["duration"])
    return video


class FitOutputSizeTests(unittest.TestCase):
    def test_1350x760_is_scaled_to_max_side_1280(self):
        w, h = pipeline.fit_output_size(1350, 760, LIMIT)
        self.assertEqual(max(w, h), LIMIT)
        self.assertEqual((w, h), (1280, 720))
        self.assertEqual((w % 2, h % 2), (0, 0))

    def test_1280x720_and_smaller_are_unchanged(self):
        for size in ((1280, 720), (1280, 1280), (676, 380), (750, 418), (2, 2)):
            self.assertEqual(pipeline.fit_output_size(*size, LIMIT), size)

    def test_no_limit_means_no_change(self):
        for size in ((1350, 760), (4000, 3000)):
            self.assertEqual(pipeline.fit_output_size(*size, None), size)

    def test_aspect_ratio_is_preserved_for_landscape_portrait_and_square(self):
        for w, h in ((1350, 760), (1500, 836), (760, 1350), (836, 1500), (1400, 1400), (3840, 2160), (2000, 500)):
            nw, nh = pipeline.fit_output_size(w, h, LIMIT)
            self.assertEqual(max(nw, nh), LIMIT, (w, h))
            self.assertLessEqual(max(nw, nh), LIMIT)
            self.assertEqual((nw % 2, nh % 2), (0, 0), (w, h))
            self.assertAlmostEqual(nw / nh, w / h, delta=1.5 / min(nw, nh), msg=(w, h))   # не больше ~1 px
            self.assertLessEqual(nw, w)                                                     # никогда не увеличивается
            self.assertLessEqual(nh, h)

    def test_odd_limit_still_gives_even_sides(self):
        nw, nh = pipeline.fit_output_size(2000, 1000, 1281)
        self.assertEqual((nw % 2, nh % 2), (0, 0))
        self.assertLessEqual(max(nw, nh), 1281)


@unittest.skipUnless(CAN_RUN, "нужны ffmpeg, ffprobe и шрифт")
class PlanningTests(unittest.TestCase):
    def plan(self, mode: str, max_side: int | None):
        first = Image.new("RGB", (1920, 1080), (90, 120, 150))
        ImageDraw.Draw(first).rectangle([200, 200, 1500, 800], fill=(250, 200, 20))
        cfg = make_cfg(mode)
        return pipeline.plan_animation(first, cfg, cfg.anim_mp4_max_pixels, None, fixed_density=True,
                                       max_side=max_side)

    def test_default_config_has_no_frame_limit_and_policy_is_1280(self):
        self.assertIsNone(EngineConfig().frame_max_side)
        self.assertEqual(EngineConfig().gif_max_frame_side, LIMIT)
        for mode in (STANDARD, DETAILED):
            self.assertEqual(make_cfg(mode).gif_max_frame_side, LIMIT)

    def test_grid_is_not_changed_by_the_limit_only_output_size(self):
        for mode, cols in ((STANDARD, 75), (DETAILED, 150)):
            plain_cfg, plain, _, plain_thr = self.plan(mode, None)
            lim_cfg, limited, _, lim_thr = self.plan(mode, LIMIT)
            self.assertEqual(limited, plain, mode)                     # те же колонки, строки, ячейка, шрифт
            self.assertEqual(limited.cols, cols)
            self.assertEqual(plain_thr, lim_thr)
            self.assertIsNone(plain_cfg.frame_max_side)
            self.assertEqual(lim_cfg.frame_max_side, LIMIT)
            self.assertEqual(pipeline.output_size(plain, plain_cfg), (plain.out_w, plain.out_h))
            self.assertLessEqual(max(pipeline.output_size(limited, lim_cfg)), LIMIT)

    def test_modes_stay_different_after_limit(self):
        std_cfg, std, _, _ = self.plan(STANDARD, LIMIT)
        det_cfg, det, _, _ = self.plan(DETAILED, LIMIT)
        self.assertEqual((std.cols, det.cols), (75, 150))
        std_size, det_size = pipeline.output_size(std, std_cfg), pipeline.output_size(det, det_cfg)
        self.assertGreater(det_size[0], std_size[0])                   # Detailed по-прежнему крупнее Standard
        self.assertLessEqual(max(std_size), LIMIT)
        self.assertEqual(max(det_size), LIMIT)

    def test_render_frame_scales_only_when_configured(self):
        for mode in (STANDARD, DETAILED):
            first = Image.new("RGB", (640, 360), (30, 90, 160))
            for max_side in (None, LIMIT):
                cfg = make_cfg(mode)
                acfg, grid, glyphs, thr = pipeline.plan_animation(first, cfg, cfg.anim_mp4_max_pixels, None,
                                                                  fixed_density=True, max_side=max_side)
                image = pipeline.render_frame(first, grid, glyphs, acfg, thr)
                self.assertEqual(image.size, pipeline.fit_output_size(grid.out_w, grid.out_h, max_side), mode)

    def test_photo_pipeline_does_not_use_the_limit(self):
        # run() (фото) не вызывает plan_animation: frame_max_side у фото всегда None
        src = Path(tempfile.mkdtemp(prefix="фото лимит "))
        self.addCleanup(shutil.rmtree, src, ignore_errors=True)
        Image.new("RGB", (1200, 900), (40, 80, 160)).save(src / "p.png")
        for mode in (STANDARD, DETAILED):
            cfg = make_cfg(mode, src / mode)
            result = pipeline.run(src / "p.png", cfg, log=lambda m: None)
            with Image.open(result.output_path) as out:
                self.assertEqual(out.size, (result.grid.out_w, result.grid.out_h), mode)


@unittest.skipUnless(CAN_RUN, "нужны ffmpeg, ffprobe и шрифт")
class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="лимит 1280 "))
        cls.mp4 = cls.tmp / "видео.mp4"                    # 640x360, со звуком: 150 колонок дают кадр шире 1280
        ff("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=10:duration=2",
           "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-shortest", str(cls.mp4))
        cls.silent = cls.tmp / "анимация.mp4"              # Telegram Animation: MP4 без звука
        ff("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=10:duration=2", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", str(cls.silent))
        cls.gif = cls.tmp / "гиф.gif"                      # 480x270, 6 кадров по 100 мс
        frames = []
        for i in range(6):
            img = Image.new("RGB", (480, 270), (20 * i, 40, 200 - 25 * i))
            ImageDraw.Draw(img).rectangle([10 + i * 30, 10, 60 + i * 30, 250], fill=(255, 255 - 40 * i, 0))
            frames.append(img)
        frames[0].save(cls.gif, save_all=True, append_images=frames[1:], duration=100, loop=0)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def convert(self, src: Path, mode: str, name: str, *, animation: bool):
        spy, log = FrameSpy(), []
        cfg = make_cfg(mode, self.tmp / name)
        with mock.patch.object(media, "render_frame", spy):
            if src.suffix == ".gif":
                out = media.convert_gif_to_mp4(src, cfg, log.append)
            else:
                out = media.convert_video(media.probe_video(src), cfg, animation=animation, log=log.append)
        return out, spy, log

    def check_gif_animation(self, src: Path, mode: str, name: str):
        out, spy, log = self.convert(src, mode, name, animation=True)
        grid = spy.calls[0][0]
        info = video_stream(out)
        expected = pipeline.fit_output_size(grid.out_w, grid.out_h, LIMIT)
        encoded = (expected[0] + expected[0] % 2, expected[1] + expected[1] % 2)   # _Encoder добивает до чётных
        self.assertEqual((info["width"], info["height"]), encoded, (mode, name))
        self.assertLessEqual(max(info["width"], info["height"]), LIMIT)
        self.assertTrue(all(size == expected for _, _, size in spy.calls))      # все кадры одного размера
        self.assertEqual(info["codec_name"], "h264")
        self.assertFalse(info["has_audio"])
        self.assertLessEqual(info["duration"], 5.05)
        return grid, info, log

    def test_mp4_to_gif_animation_is_limited_in_both_modes(self):
        results = {}
        for mode in (STANDARD, DETAILED):
            results[mode] = self.check_gif_animation(self.mp4, mode, f"mp4-{mode}")
        (std_grid, std_info, _), (det_grid, det_info, det_log) = results[STANDARD], results[DETAILED]
        self.assertEqual((std_grid.cols, det_grid.cols), (75, 150))              # режимы по-прежнему разные
        self.assertGreater(det_info["width"], std_info["width"])
        self.assertGreater(det_grid.out_w, LIMIT)                                  # без ограничения кадр был бы шире 1280
        self.assertEqual(max(det_info["width"], det_info["height"]), LIMIT)        # Detailed доведён до 1280
        self.assertTrue(any("уменьшается до" in line for line in det_log), "\n".join(det_log))
        self.assertAlmostEqual(det_info["width"] / det_info["height"], det_grid.out_w / det_grid.out_h, delta=0.01)

    def test_telegram_animation_mp4_without_audio_is_limited_in_both_modes(self):
        for mode in (STANDARD, DETAILED):
            self.check_gif_animation(self.silent, mode, f"tg-{mode}")

    def test_source_gif_to_gif_animation_is_limited_in_both_modes(self):
        cols = {}
        for mode in (STANDARD, DETAILED):
            grid, info, _ = self.check_gif_animation(self.gif, mode, f"gif-{mode}")
            cols[mode] = grid.cols
        self.assertEqual(cols, {STANDARD: 75, DETAILED: 150})

    def test_regular_mp4_video_is_not_limited(self):
        for mode in (STANDARD, DETAILED):
            out, spy, _ = self.convert(self.mp4, mode, f"video-{mode}", animation=False)
            grid = spy.calls[0][0]
            info = video_stream(out)
            self.assertEqual((info["width"], info["height"]), (grid.out_w + grid.out_w % 2, grid.out_h + grid.out_h % 2))
            self.assertTrue(info["has_audio"], mode)                                  # звук сохранён
        det = video_stream(out)
        self.assertGreater(det["width"], LIMIT)                                        # Detailed-видео остаётся шире 1280

    def test_encoding_settings_and_frame_rate_are_unchanged(self):
        out, spy, _ = self.convert(self.mp4, DETAILED, "enc", animation=True)
        info = video_stream(out)
        self.assertEqual(info["r_frame_rate"], "10/1")                                 # fps как у исходника
        self.assertEqual(int(info["nb_frames"]), 20)                                   # число кадров не изменилось
        self.assertEqual(len(spy.calls), 20)
        cfg = make_cfg(DETAILED)
        self.assertEqual((cfg.mp4_crf, cfg.mp4_preset, cfg.gif_max_seconds), (18, "medium", 5.0))

    def test_single_mechanism_is_used_by_every_gif_path(self):
        seen = []
        real = media.plan_animation

        def spy(*args, **kwargs):
            seen.append(kwargs.get("max_side"))
            return real(*args, **kwargs)

        with mock.patch.object(media, "plan_animation", spy):
            self.convert(self.mp4, DETAILED, "m1", animation=True)       # MP4 -> GIF-анимация
            self.convert(self.silent, STANDARD, "m2", animation=True)    # Telegram Animation
            self.convert(self.gif, DETAILED, "m3", animation=True)       # исходный GIF
            self.convert(self.mp4, DETAILED, "m4", animation=False)      # обычное видео
        self.assertEqual(seen, [LIMIT, LIMIT, LIMIT, None])

    def test_service_paths_apply_the_limit_for_animation_only(self):
        service = ConversionService(self.tmp / "svc", EngineConfig(font_path=FONT, workers=2), lambda m: None)
        for src, animation in ((self.mp4, True), (self.silent, True), (self.gif, False)):
            for mode in ("standard", "detailed"):
                result = service.convert(src, mode, animation=animation, keep_audio=False, allow_truncation=True)
                info = video_stream(result.output_path)
                self.assertLessEqual(max(info["width"], info["height"]), LIMIT, (src.name, mode))
        video = service.convert(self.mp4, "detailed", animation=False, keep_audio=True)
        self.assertGreater(video_stream(video.output_path)["width"], LIMIT)           # видео не ограничено


if __name__ == "__main__":
    unittest.main()
