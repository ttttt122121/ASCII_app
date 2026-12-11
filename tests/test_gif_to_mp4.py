"""GIF -> MP4-анимация: длительности кадров, прозрачность и disposal, лимит 5 секунд, MP4 без звука.

Запуск: python -m unittest tests.test_gif_to_mp4 -v   (нужны ffmpeg, ffprobe и шрифт)
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageFont

import engine.glyphs as glyphs_mod
from engine import media
from engine.config import EngineConfig

FFMPEG, FFPROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")
FONT = next((Path(c) for c in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", r"C:\Windows\Fonts\consolab.ttf")
             if Path(c).is_file()), None)
_old_family = glyphs_mod.EXPECTED_FAMILY

# индекс 0 - прозрачный
PALETTE = bytes([255, 0, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255])
BLACK, RED, GREEN, BLUE = (0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)


def setUpModule():
    if FONT:
        glyphs_mod.EXPECTED_FAMILY = ImageFont.truetype(str(FONT), 16).getname()[0]


def tearDownModule():
    glyphs_mod.EXPECTED_FAMILY = _old_family


def lzw(pixels):
    """Несжатый поток LZW: код очистки перед каждым пикселем, ширина кода всегда 3 бита."""
    codes = [c for p in pixels for c in (4, p)] + [5]
    bits = sum(c << (3 * i) for i, c in enumerate(codes))
    data = bits.to_bytes((3 * len(codes) + 7) // 8, "little")
    blocks = b"".join(bytes([len(data[i:i + 255])]) + data[i:i + 255] for i in range(0, len(data), 255))
    return b"\x02" + blocks + b"\x00"


def write_gif(path, frames, size=(64, 48)):
    """frames: (индекс цвета, (left, top, w, h), длительность в сотых с, disposal)."""
    out = b"GIF89a" + struct.pack("<HHBBB", *size, 0x81, 0, 0) + PALETTE
    for color, (left, top, w, h), delay, disposal in frames:
        out += b"\x21\xf9\x04" + struct.pack("<BHB", (disposal << 2) | 1, delay, 0) + b"\x00"
        out += b"\x2c" + struct.pack("<HHHHB", left, top, w, h, 0) + lzw([color] * (w * h))
    path.write_bytes(out + b"\x3b")
    return path


class FakeEncoder:
    """Вместо _Encoder: запоминает частоту и переданные кадры."""

    def __init__(self, info, w, h, tmp, keep_audio, cfg):
        FakeEncoder.last = self
        self.fps, self.keep_audio, self.tmp, self.frames = info.fps, keep_audio, tmp, []

    def write(self, data):
        self.frames.append(data)

    def finish(self):
        self.tmp.write_bytes(b"fake")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


@unittest.skipUnless(FFMPEG and FFPROBE and FONT, "нужны ffmpeg, ffprobe и шрифт")
class GifToMp4Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="гиф в видео "))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def convert(self, src, confirm=None):
        cfg = EngineConfig(font_path=FONT, output_dir=self.tmp / "результат", workers=2)
        return media.convert_gif_to_mp4(src, cfg, log=lambda m: None, confirm=confirm)

    def captured(self, src):
        """Кадры, уходящие в кодировщик, без ASCII-отрисовки: (частота, список изображений)."""
        with mock.patch.object(media, "_Encoder", FakeEncoder), \
                mock.patch.object(media, "render_frame", lambda img, *a: img):
            self.convert(src)
        enc = FakeEncoder.last
        self.assertFalse(enc.keep_audio)
        return enc.fps, [Image.frombytes("RGB", (64, 48), data) for data in enc.frames]

    def probe(self, path):
        r = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
                            str(path)], capture_output=True, check=True)
        data = json.loads(r.stdout.decode("utf-8"))
        return data["streams"], float(data["format"]["duration"])

    def test_frame_durations_and_order(self):
        full = (0, 0, 64, 48)
        # 100, 250, 50 мс и нулевая задержка (показывается 100 мс, как в браузерах)
        src = write_gif(self.tmp / "ритм.gif", [(1, full, 10, 1), (2, full, 25, 1), (3, full, 5, 1), (1, full, 0, 1)])
        fps, frames = self.captured(src)
        self.assertEqual(fps, Fraction(20))                                   # шаг 50 мс
        self.assertEqual([f.getpixel((5, 5)) for f in frames], [RED] * 2 + [GREEN] * 5 + [BLUE] + [RED] * 2)

    def test_transparency_and_disposal(self):
        src = write_gif(self.tmp / "слои.gif", [
            (1, (0, 0, 32, 48), 10, 1),       # левая половина красная, правая прозрачная
            (2, (40, 8, 8, 8), 10, 2),        # зелёный квадрат, затем область очищается
            (3, (40, 24, 8, 8), 10, 3),       # синий квадрат, затем возврат к предыдущему
            (0, (0, 0, 64, 48), 10, 1),       # полностью прозрачный кадр
        ])
        _, frames = self.captured(src)
        left, green, blue = (5, 5), (44, 12), (44, 28)
        seen = [[f.getpixel(p) for p in (left, green, blue)] for f in frames]
        self.assertEqual(seen, [[RED, BLACK, BLACK], [RED, GREEN, BLACK], [RED, BLACK, BLUE], [RED, BLACK, BLACK]])

    def test_truncated_to_five_seconds_and_cancel(self):
        full = (0, 0, 64, 48)
        src = write_gif(self.tmp / "длинный.gif", [(1 + i % 3, full, 90, 1) for i in range(8)])      # 7.2 с
        with self.assertRaises(media.ConversionCancelled):
            self.convert(src, confirm=lambda p: False)
        self.assertFalse((self.tmp / "результат").exists())
        plans = []
        out = self.convert(src, confirm=lambda p: plans.append(p) or True)
        self.assertEqual([(p.truncated, p.source_seconds) for p in plans], [(True, 7.2)])
        self.assertAlmostEqual(self.probe(out)[1], 5.0, places=2)

    def test_creates_h264_mp4_without_audio(self):
        src = write_gif(self.tmp / "мой ролик.gif", [(1, (0, 0, 64, 48), 20, 1), (2, (0, 0, 64, 48), 30, 1)])
        out = self.convert(src, confirm=mock.Mock(side_effect=AssertionError("подтверждение не нужно")))
        self.assertEqual(out.name, "мой ролик_ascii_anim.mp4")
        streams, duration = self.probe(out)
        self.assertEqual([(s["codec_type"], s["codec_name"], s["pix_fmt"]) for s in streams],
                         [("video", "h264", "yuv420p")])
        self.assertAlmostEqual(duration, 0.5, places=2)
        self.assertEqual([p.name for p in out.parent.iterdir()], [out.name])  # без временных файлов


if __name__ == "__main__":
    unittest.main()
