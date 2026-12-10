"""Интеграция нового кодировщика: GIF -> GIF использует engine/gifenc.py, MP4 -> GIF - прежний путь.

Запуск: python -m unittest tests.test_gif_integration -v
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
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


def frame(seed, shift):
    """Детальный кадр 240x160: слева 20% абсолютно чёрные."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:160, 0:240]
    a = (128 + 70 * np.sin((xx + shift) / 5.0) * np.cos(yy / 4.0))[..., None] * np.array([1.0, 0.8, 0.6])
    a = np.clip(a + rng.normal(0, 30, (160, 240, 3)), 0, 255).astype(np.uint8)
    a[:, :48] = 0
    return Image.fromarray(a)


@unittest.skipUnless(FONT, "нет шрифта для рендеринга")
class GifToGifEncoderIntegration(unittest.TestCase):
    def test_gif_to_gif_uses_new_encoder_and_mp4_to_gif_does_not(self):
        tmp = Path(tempfile.mkdtemp(prefix="гиф интеграция "))
        self.addCleanup(shutil.rmtree, tmp, True)
        durations = [100, 200, 50, 300, 100]
        frames = [frame(i, i * 7) for i in range(5)]
        src = tmp / "исходный.gif"
        frames[0].save(src, save_all=True, append_images=frames[1:], duration=durations, loop=2)
        cfg = config_for_mode(STANDARD, EngineConfig(font_path=FONT, output_dir=tmp / "out", workers=2))

        with mock.patch.object(media, "GifWriter", wraps=media.GifWriter) as writer:
            out = media.convert_gif(src, cfg, log=lambda m: None)
        self.assertEqual(writer.call_count, 1)                            # новый кодировщик
        self.assertEqual(out.name, "исходный_ascii.gif")
        with Image.open(out) as im:
            decoded = [np.asarray(f.convert("RGB")) for f in ImageSequence.Iterator(im)]
            got = [f.info["duration"] for f in ImageSequence.Iterator(im)]
            loop = im.info.get("loop")
        self.assertEqual((got, loop, len(decoded)), (durations, 2, 5))    # длительности и loop сохранены
        self.assertTrue(all((d[:, :decoded[0].shape[1] // 10] == 0).all() for d in decoded))   # чёрный точен
        if FFMPEG:                                                        # второй декодер видит то же самое
            r = subprocess.run([FFMPEG, "-v", "error", "-i", str(out), "-fps_mode", "passthrough",
                                "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
            self.assertEqual(r.stderr, b"")
            h, w = decoded[0].shape[:2]
            ff = np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w, 3)
            self.assertEqual(len(ff), 5)
            for a, b in zip(ff, decoded):
                np.testing.assert_array_equal(a, b)

            video = tmp / "видео.mp4"
            subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                            "testsrc2=size=160x120:rate=5:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            str(video)], check=True, capture_output=True)
            with mock.patch.object(media, "GifWriter", wraps=media.GifWriter) as writer2:
                gif = media.convert_video(media.probe_video(video), cfg, to_gif=True, log=lambda m: None)
            self.assertEqual(writer2.call_count, 0)                       # MP4 -> GIF: прежний кодировщик
            with Image.open(gif) as im:
                self.assertEqual(sum(f.info["duration"] for f in ImageSequence.Iterator(im)), 2000)


if __name__ == "__main__":
    unittest.main()
