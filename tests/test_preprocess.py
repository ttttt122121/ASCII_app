"""Тесты загрузки изображений: файл закрывается, прозрачность и EXIF обрабатываются как раньше."""
from __future__ import annotations

import gc
import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from engine.preprocess import load_image


class LoadImageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="загрузка "))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_gif_is_loaded_and_file_closed(self):
        path = self.tmp / "one.gif"
        Image.new("RGB", (9, 7), (10, 20, 30)).save(path)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            img = load_image(path)
            gc.collect()
        self.assertEqual((img.mode, img.size), ("RGB", (9, 7)))
        self.assertEqual([w for w in caught if issubclass(w.category, ResourceWarning)], [])

    def test_transparency_is_replaced_with_black(self):
        path = self.tmp / "alpha.png"
        img = Image.new("RGBA", (4, 3), (0, 0, 0, 0))
        img.putpixel((0, 0), (255, 0, 0, 255))
        img.save(path)

        loaded = load_image(path)
        self.assertEqual(loaded.mode, "RGB")
        self.assertEqual(loaded.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(loaded.getpixel((3, 2)), (0, 0, 0))

    def test_exif_orientation_is_applied(self):
        path = self.tmp / "rotated.jpg"
        img = Image.new("RGB", (6, 4), (5, 6, 7))
        exif = Image.Exif()
        exif[0x0112] = 6                                   # поворот на 90 градусов
        img.save(path, exif=exif)
        self.assertEqual(load_image(path).size, (4, 6))


if __name__ == "__main__":
    unittest.main()
