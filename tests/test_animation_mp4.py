"""Режим GIF-анимации для MP4: результат - MP4 H.264 без звука, стандартная детализация, до 5 секунд.

Запуск: python -m unittest tests.test_animation_mp4 -v   (нужны ffmpeg, ffprobe и шрифт)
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

from PIL import ImageFont

import engine.glyphs as glyphs_mod
from engine import media
from engine.config import DETAILED, STANDARD, EngineConfig, config_for_mode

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


def probe(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
                       capture_output=True, check=True)
    data = json.loads(r.stdout.decode("utf-8"))
    streams = {}
    for s in data["streams"]:
        streams.setdefault(s["codec_type"], s)
    return streams, float(data["format"]["duration"])


def cols(lines):
    return int(next(re.search(r"сетка (\d+)x", l).group(1) for l in lines if re.search(r"сетка (\d+)x", l)))


@unittest.skipUnless(FFMPEG and FFPROBE and FONT, "нужны ffmpeg, ffprobe и шрифт")
class AnimationMp4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="анимация "))
        cls.long = cls.tmp / "длинное видео.mp4"            # 8 с, 15 кадров/с, есть звук
        ff("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=8", "-f", "lavfi", "-i",
           "sine=frequency=440:duration=8", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.long))
        cls.short = cls.tmp / "короткое видео.mp4"          # 3 с со звуком
        ff("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=3", "-f", "lavfi", "-i",
           "sine=frequency=440:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.short))
        cls.ntsc = cls.tmp / "ntsc.mp4"                     # 7 с, 29.97 кадров/с
        ff("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30000/1001:duration=7", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", str(cls.ntsc))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cfg(self, mode, out):
        return config_for_mode(mode, EngineConfig(font_path=FONT, output_dir=self.tmp / out, workers=2))

    def animate(self, video, out, mode=STANDARD, confirm=None, log=None):
        return media.convert_video(media.probe_video(video), self.cfg(mode, out), animation=True,
                                   log=log or (lambda m: None), confirm=confirm)

    def test_over_limit_h264_no_audio_5s_standard_mode_direct_decode(self):
        real_popen, commands, plans, log = subprocess.Popen, [], [], []

        def spy(cmd, *a, **k):
            commands.append(list(cmd))
            return real_popen(cmd, *a, **k)

        with mock.patch.object(subprocess, "Popen", spy):
            out = self.animate(self.long, "анимация-длинная", STANDARD,
                               confirm=lambda p: plans.append(p) or True, log=log.append)
        self.assertEqual(out.name, "длинное видео_ascii_anim.mp4")
        self.assertEqual([p.truncated for p in plans], [True])                # предупреждение показано
        streams, duration = probe(out)
        self.assertEqual(streams["video"]["codec_name"], "h264")
        self.assertEqual(streams["video"]["pix_fmt"], "yuv420p")
        self.assertNotIn("audio", streams)                                    # звука нет, хотя в источнике он был
        self.assertEqual(streams["video"]["r_frame_rate"], "15/1")            # FPS источника
        self.assertEqual(streams["video"]["nb_frames"], "75")                 # ровно 5 с * 15 кадров/с
        self.assertAlmostEqual(duration, 5.0, places=2)
        self.assertEqual(int(streams["video"]["width"]) % 2, 0)
        # стандартная детализация: 4 px исходника на символ (320 // 4), суффикса _detailed нет
        self.assertEqual(cols(log), 80)
        self.assertFalse(any("_detailed" in p.name for p in (self.tmp / "анимация-длинная").iterdir()))
        # прямая обработка исходника, без промежуточного MP4: один декодер (с лимитом) и один кодировщик
        decoders = [c for c in commands if "pipe:1" in c]
        encoders = [c for c in commands if "pipe:0" in c]
        self.assertEqual((len(decoders), len(encoders)), (1, 1))
        self.assertIn("-t", decoders[0])
        self.assertIn("-an", encoders[0])
        self.assertNotIn("-c:a", encoders[0])

    def test_detailed_mode_is_applied_to_animation(self):
        log = []
        out = self.animate(self.long, "анимация-детализированная", DETAILED,
                           confirm=lambda p: True, log=log.append)
        self.assertEqual(out.name, "длинное видео_ascii_detailed_anim.mp4")
        self.assertEqual(cols(log), 160)                                      # 2 px исходника на символ (320 // 2)
        streams, duration = probe(out)
        self.assertEqual((streams["video"]["codec_name"], streams["video"]["nb_frames"]), ("h264", "75"))
        self.assertNotIn("audio", streams)
        self.assertAlmostEqual(duration, 5.0, places=2)

    def test_short_video_needs_no_confirmation_and_keeps_all_frames(self):
        confirm = mock.Mock(return_value=True)
        out = self.animate(self.short, "анимация-короткая", confirm=confirm)
        confirm.assert_not_called()
        streams, duration = probe(out)
        self.assertEqual((streams["video"]["nb_frames"], "audio" in streams), ("45", False))
        self.assertAlmostEqual(duration, 3.0, places=2)

    def test_ntsc_never_exceeds_five_seconds(self):
        out = self.animate(self.ntsc, "анимация-ntsc", confirm=lambda p: True)
        streams, duration = probe(out)
        self.assertEqual(streams["video"]["r_frame_rate"], "30000/1001")
        self.assertEqual(streams["video"]["nb_frames"], "149")                # floor(5 * 29.97)
        self.assertLessEqual(duration, 5.0)

    def test_cancel_creates_no_files(self):
        out_dir = self.tmp / "анимация-отмена"
        with self.assertRaises(media.ConversionCancelled):
            media.convert_video(media.probe_video(self.long), self.cfg(STANDARD, "анимация-отмена"), animation=True,
                                log=lambda m: None, confirm=lambda p: False)
        self.assertFalse(out_dir.exists())

    def test_regular_mp4_unchanged_no_limit_audio_kept_and_detailed_name(self):
        info = media.probe_video(self.long)
        std = media.convert_video(info, self.cfg(STANDARD, "обычный"), keep_audio=True, log=lambda m: None)
        streams, duration = probe(std)
        self.assertEqual(std.name, "длинное видео_ascii.mp4")
        self.assertEqual((streams["video"]["nb_frames"], streams["audio"]["codec_name"]), ("120", "aac"))   # все 8 с и звук
        self.assertGreater(duration, 7.9)
        det = media.convert_video(info, self.cfg(DETAILED, "обычный"), keep_audio=False, log=lambda m: None)
        self.assertEqual(det.name, "длинное видео_ascii_detailed.mp4")
        self.assertNotIn("audio", probe(det)[0])                              # удаление звука работает как раньше

    def test_animation_and_to_gif_are_mutually_exclusive(self):
        with self.assertRaises(ValueError):
            media.convert_video(media.probe_video(self.short), self.cfg(STANDARD, "x"), to_gif=True, animation=True)


if __name__ == "__main__":
    unittest.main()
