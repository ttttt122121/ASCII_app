"""Интеграция MP4 -> GIF: используется прежний путь записи через Pillow.

Запуск: python -m unittest tests.test_gif_integration -v
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageFont, ImageSequence

import engine.glyphs as glyphs_mod
from engine import media
from engine.config import STANDARD, EngineConfig, config_for_mode

FFMPEG = shutil.which("ffmpeg")
FONT = next((Path(c) for c in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", r"C:\Windows\Fonts\consolab.ttf")
             if Path(c).is_file()), None)
_old_family = glyphs_mod.EXPECTED_FAMILY


def setUpModule():
    if FONT:
        glyphs_mod.EXPECTED_FAMILY = ImageFont.truetype(str(FONT), 16).getname()[0]


def tearDownModule():
    glyphs_mod.EXPECTED_FAMILY = _old_family


@unittest.skipUnless(FONT and FFMPEG, "нужны ffmpeg и шрифт")
class Mp4ToGifIntegration(unittest.TestCase):
    def test_mp4_to_gif_keeps_durations(self):
        tmp = Path(tempfile.mkdtemp(prefix="гиф интеграция "))
        self.addCleanup(shutil.rmtree, tmp, True)

        video = tmp / "видео.mp4"
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=160x120:rate=5:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(video)], check=True, capture_output=True)

        cfg = config_for_mode(STANDARD, EngineConfig(font_path=FONT, output_dir=tmp / "out", workers=2))
        gif = media.convert_video(media.probe_video(video), cfg, to_gif=True, log=lambda m: None)
        self.assertEqual(gif.name, "видео_ascii.gif")
        with Image.open(gif) as im:
            self.assertEqual(sum(f.info["duration"] for f in ImageSequence.Iterator(im)), 2000)


if __name__ == "__main__":
    unittest.main()
