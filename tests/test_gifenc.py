"""Минимальные проверки независимого GIF-кодировщика (engine/gifenc.py): python -m unittest tests.test_gifenc -v

Корректность проверяется декодированием и сверкой пикселей: Pillow (композиция кадров с прозрачностью и
disposal) и, если установлен, FFmpeg как второй, независимый декодер.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image, ImageSequence

from engine.gifenc import GifError, GifPalette, GifWriter

FFMPEG = shutil.which("ffmpeg")
H, W = 48, 80


def decode_pillow(path):
    with Image.open(path) as im:
        frames = [np.asarray(f.convert("RGB")) for f in ImageSequence.Iterator(im)]
        return frames, [f.info["duration"] for f in ImageSequence.Iterator(im)], im.info.get("loop")


def scene(i):
    """Фон с чёрной полосой, движущийся прямоугольник и «буква» из нескольких цветов; все цвета - плоские."""
    a = np.full((H, W, 3), (20, 60, 90), np.uint8)
    a[:, :10] = 0                                                        # чёрная область
    a[5:15, 20:60] = (200, 200, 40)                                      # статичный объект
    x = 12 + i * 5
    a[25:40, x:x + 12] = [(255, 0, 0), (0, 255, 0), (0, 0, 255)][i % 3]  # движущийся объект
    return a


def write(path, frames, delays, palette, loop=3, tolerance=0):
    with GifWriter(path, W, H, palette, loop=loop, tolerance=tolerance) as gif:
        for a, d in zip(frames, delays):
            gif.add(a, d)
    return gif


class GifEncoderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gifenc "))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_exact_roundtrip_durations_loop_merging_and_black(self):
        frames = [scene(i) for i in range(6)]
        frames.insert(3, frames[2].copy())                              # одинаковые подряд кадры объединяются
        frames.insert(4, frames[2].copy())
        delays = [10, 20, 5, 30, 40, 10, 10, 7]
        pal = GifPalette.build(frames)
        self.assertTrue(pal.exact)
        gif = write(self.tmp / "a.gif", frames, delays, pal)
        self.assertEqual((gif.frames_in, gif.frames_out), (8, 6))
        decoded, durations, loop = decode_pillow(self.tmp / "a.gif")
        expected = [frames[i] for i in (0, 1, 2, 5, 6, 7)]
        self.assertEqual(len(decoded), 6)
        for got, want in zip(decoded, expected):
            np.testing.assert_array_equal(got, want)                    # пиксельная точность композиции кадров
        self.assertEqual(durations, [100, 200, (5 + 30 + 40) * 10, 100, 100, 70])
        self.assertEqual(loop, 3)
        self.assertTrue(all((d[:, :10] == 0).all() for d in decoded))   # чёрный точен

    @unittest.skipUnless(FFMPEG, "нет ffmpeg")
    def test_ffmpeg_decodes_identically(self):
        frames = [scene(i) for i in range(8)]
        write(self.tmp / "f.gif", frames, [10] * 8, GifPalette.build(frames), loop=None)
        r = subprocess.run([FFMPEG, "-v", "error", "-i", str(self.tmp / "f.gif"), "-fps_mode", "passthrough",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
        self.assertEqual(r.stderr, b"")
        got = np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W, 3)
        pil, _, _ = decode_pillow(self.tmp / "f.gif")
        self.assertEqual(len(got), len(pil))
        for a, b in zip(got, pil):
            np.testing.assert_array_equal(a, b)                         # оба декодера дают одну картинку

    def test_tolerance_no_error_accumulation_and_black_transitions_exact(self):
        # медленное затухание цвета (по 1 уровню за кадр) и чёрный, появляющийся/исчезающий в разных местах
        frames, tol = [], 8
        for i in range(60):
            a = np.full((H, W, 3), 0, np.uint8)
            a[:, 20:] = (100 - i, 100 - i, 100 - i)
            if i % 2:
                a[10:20, 30:50] = 0                                     # переход в чёрный
            if i % 3 == 0:
                a[30:40, 5:15] = (2, 2, 2)                              # тёмная деталь рядом с чёрным
            frames.append(a)
        pal = GifPalette.build(frames, max_samples=len(frames))        # палитра по всем кадрам: ошибка палитры = 0
        self.assertTrue(pal.exact)
        write(self.tmp / "t.gif", frames, [5] * 60, pal, tolerance=tol)
        decoded, _, _ = decode_pillow(self.tmp / "t.gif")
        for src, dec in zip(frames, decoded):
            black = ~src.any(2)
            self.assertFalse(dec[black].any(), "чёрные пиксели исходника должны остаться (0,0,0)")
            self.assertTrue(dec[~black].any(1).all(), "тёмные детали не должны превращаться в чёрный")
            err = np.abs(src.astype(int) - dec.astype(int)).max()
            self.assertLessEqual(err, tol)                              # ошибка не копится: не больше допуска
        lossless = write(self.tmp / "l.gif", frames, [5] * 60, pal, tolerance=0)
        self.assertLess((self.tmp / "t.gif").stat().st_size, (self.tmp / "l.gif").stat().st_size)
        # палитра по выборке 12 кадров: оттенки вне выборки уходят на ближайший цвет палитры;
        # показанная ошибка не больше допуска плюс ошибка палитры (она здесь не больше 4)
        sampled = GifPalette.build(frames)
        write(self.tmp / "s.gif", frames, [5] * 60, sampled, tolerance=tol)
        for src, dec in zip(frames, decode_pillow(self.tmp / "s.gif")[0]):
            pal_err = np.abs(src.astype(int) - sampled.colors[sampled.map(src)].astype(int)).max()
            self.assertLessEqual(np.abs(src.astype(int) - dec.astype(int)).max(), tol + pal_err)
            self.assertFalse(dec[~src.any(2)].any())

    def test_palette_median_cut_is_deterministic_with_exact_black(self):
        rng = np.random.default_rng(3)
        frames = [rng.integers(0, 256, (H, W, 3), dtype=np.uint8) for _ in range(20)]
        frames[0][:5] = 0
        p1, p2 = GifPalette.build(frames, 256), GifPalette.build(frames, 256)
        self.assertFalse(p1.exact)
        self.assertEqual(p1.table, p2.table)                            # детерминированность
        self.assertLessEqual(len(p1.colors) + 1, 256)                   # вместе с прозрачным индексом
        self.assertEqual(tuple(p1.colors[0]), (0, 0, 0))
        self.assertTrue((p1.map(frames[0])[:5] == 0).all())             # чёрный -> индекс 0
        write(self.tmp / "n.gif", frames[:5], [4] * 5, p1)
        a, b = decode_pillow(self.tmp / "n.gif")[0], [p1.colors[p1.map(f)] for f in frames[:5]]
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)                         # декодированный кадр = цвета палитры

    def test_overlong_delay_abort_and_errors(self):
        a = np.zeros((H, W, 3), np.uint8)
        pal = GifPalette.build([a])
        write(self.tmp / "o.gif", [a, a, a], [30000] * 3, pal, loop=None)
        _, durations, loop = decode_pillow(self.tmp / "o.gif")
        self.assertEqual(sum(durations), 90000 * 10)                    # слияние не переполняет 16 бит
        self.assertIsNone(loop)
        with self.assertRaises(GifError):                                # пустой GIF - ошибка, а не пустой файл
            with GifWriter(self.tmp / "e.gif", W, H, pal):
                pass
        with self.assertRaises(RuntimeError):                           # при исключении запись прерывается
            with GifWriter(self.tmp / "x.gif", W, H, pal) as gif:
                gif.add(a, 5)
                raise RuntimeError("сбой")
        wrong = GifWriter(self.tmp / "v.gif", W, H, pal)
        with self.assertRaises(ValueError):
            wrong.add(np.zeros((5, 5, 3), np.uint8), 5)
        wrong.abort()


if __name__ == "__main__":
    unittest.main()
