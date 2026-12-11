"""Точка входа: python main.py [путь_к_файлу]

Фотография (PNG/JPG и т.п.) -> PNG. Анимированный GIF -> GIF или GIF-анимация. Видео MP4 -> MP4 или GIF-анимация.
"""
from __future__ import annotations

import sys
from pathlib import Path

from engine.config import DETAILED, STANDARD, EngineConfig, config_for_mode
from engine.glyphs import FontError
from engine.media import (ConversionCancelled, GifPlan, MediaError, convert_gif, convert_gif_to_mp4,
                          convert_video, is_animated_gif, probe_video)
from engine.pipeline import run


def ask_choice(title: str, options: list[str]) -> int:
    """Номер варианта (с 1); Enter или конец ввода - первый вариант (по умолчанию)."""
    print(title)
    for i, text in enumerate(options, 1):
        print(f"  {i} - {text}" + ("  (по умолчанию)" if i == 1 else ""))
    while True:
        try:
            raw = input("Выбор [1]: ").strip()
        except EOFError:
            return 1
        if not raw:
            return 1
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw)
        print(f"Введите число от 1 до {len(options)}.")


def ask_mode() -> EngineConfig:
    """Выбор режима детализации; сам движок получает только готовую конфигурацию."""
    choice = ask_choice("Режим детализации:", ["Стандартный",
                                               "Детализированный (больше символов, обработка заметно дольше)"])
    return config_for_mode(DETAILED if choice == 2 else STANDARD)


def confirm_truncation(plan: GifPlan) -> bool:
    """Предупреждение о длительности GIF; вызывается движком только если источник длиннее лимита."""
    limit = f"{plan.limit_seconds:g}"
    print(f"Исходный файл длится {plan.source_seconds:.1f} с.")
    choice = ask_choice(f"Внимание: GIF ограничен длительностью {limit} секунд. При продолжении будет обработана "
                        f"только первая часть исходного файла длительностью {limit} секунд. Продолжить?",
                        ["Продолжить", "Отмена"])
    return choice == 1


def process_video(path: Path) -> None:
    info = probe_video(path)
    audio = "есть" if info.has_audio else "нет"
    print(f"Обнаружен формат: видео MP4, {info.width}x{info.height}, {float(info.fps):.3f} кадров/с, "
          f"{info.duration:.1f} с, звук: {audio}")
    if info.vfr_uncertain:
        print("      Не удалось надёжно определить тип частоты кадров: видео будет приведено к постоянной "
              "частоте (длительность и скорость сохранятся).")
    elif info.vfr:
        print("      Переменная частота кадров: будет приведена к постоянной средней, "
              "длительность и скорость сохранятся.")
    animation = ask_choice("Формат результата:",
                           ["MP4", "GIF-анимация (MP4 H.264 без звука, до 5 секунд, стандартный режим)"]) == 2
    if animation:
        convert_video(info, EngineConfig(), animation=True, confirm=confirm_truncation)
        return
    cfg = ask_mode()
    keep_audio = True
    if info.has_audio:
        keep_audio = ask_choice("Звук:", ["сохранить оригинальный", "удалить"]) == 1
    convert_video(info, cfg, to_gif=False, keep_audio=keep_audio)


def process_gif(path: Path) -> None:
    animation = ask_choice("Формат результата:",
                           ["GIF", "GIF-анимация (MP4 H.264 без звука, до 5 секунд, стандартный режим)"]) == 2
    convert = convert_gif_to_mp4 if animation else convert_gif
    convert(path, EngineConfig(), confirm=confirm_truncation)


def main() -> int:
    interactive = len(sys.argv) < 2
    if interactive:
        raw = input("Путь к фотографии, GIF или MP4: ")
    else:
        raw = sys.argv[1]
    path = Path(raw.strip().strip('"').strip("'"))

    code = 0
    try:
        if not path.is_file():
            raise FileNotFoundError(f"Файл не найден: {path}")
        suffix = path.suffix.lower()
        if suffix == ".gif" and is_animated_gif(path):
            process_gif(path)
        elif suffix == ".mp4":
            process_video(path)
        else:
            if suffix == ".gif":
                print("GIF без анимации обрабатывается как фотография (результат - PNG).")
            run(path, ask_mode())
    except FontError as exc:
        print(f"ОШИБКА (шрифт): {exc}")
        code = 2
    except ConversionCancelled:
        print("Операция отменена. Файлы не созданы.")
    except MediaError as exc:
        print(f"ОШИБКА: {exc}")
        code = 5
    except FileNotFoundError as exc:
        print(f"ОШИБКА: {exc}")
        code = 1
    except MemoryError:
        print("ОШИБКА: не хватило оперативной памяти. Попробуйте файл меньшего размера.")
        code = 3
    except OSError as exc:
        print(f"ОШИБКА чтения/записи файла: {exc}")
        code = 1
    except KeyboardInterrupt:
        print("Прервано пользователем. Незавершённые файлы удалены.")
        code = 130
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
