"""Точка входа: python main.py [путь_к_фотографии]"""
from __future__ import annotations

import sys
from pathlib import Path

from engine.glyphs import FontError
from engine.pipeline import run


def main() -> int:
    interactive = len(sys.argv) < 2
    if interactive:
        raw = input("Путь к фотографии: ")
    else:
        raw = sys.argv[1]
    path = Path(raw.strip().strip('"').strip("'"))

    code = 0
    try:
        if not path.is_file():
            raise FileNotFoundError(f"Файл не найден: {path}")
        run(path)
    except FontError as exc:
        print(f"ОШИБКА (шрифт): {exc}")
        code = 2
    except FileNotFoundError as exc:
        print(f"ОШИБКА: {exc}")
        code = 1
    except MemoryError:
        print("ОШИБКА: не хватило оперативной памяти. Попробуйте файл меньшего размера.")
        code = 3
    except OSError as exc:
        print(f"ОШИБКА чтения/записи файла: {exc}")
        code = 1
    except Exception as exc:  # неожиданные ошибки показываем полностью
        import traceback
        traceback.print_exc()
        print(f"ОШИБКА: {exc}")
        code = 4

    if interactive:
        input("Нажмите Enter для выхода...")
    return code


if __name__ == "__main__":
    sys.exit(main())
