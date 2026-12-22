"""Тексты для пользователя. Внутренние сообщения Backend, пути и traceback сюда не попадают: только коды."""
from __future__ import annotations

START = (
    "Привет! Я превращаю фото, GIF и видео в цветной ASCII-арт.\n\n"
    "Что можно отправить:\n"
    "• фотографию или изображение JPG, PNG, WEBP — получите PNG;\n"
    "• GIF — получите MP4 (не длиннее 5 секунд);\n"
    "• видео MP4 до 30 секунд — получите видео со звуком или GIF-анимацию без звука (на выбор).\n\n"
    "Ограничение Telegram для ботов: файл не больше 20 МБ.\n"
    "Фото лучше отправлять как файл («без сжатия»), чтобы сохранить качество.\n\n"
    "Пришлите файл (для MP4 — выберите способ вывода), затем детализацию — Standard или Detailed."
)
UNSUPPORTED = "Этот формат не поддерживается. Пришлите фото (JPG, PNG, WEBP), GIF или видео MP4."
NOT_A_FILE = "Пришлите фото, GIF или видео MP4. Список возможностей — команда /start."
TOO_BIG_TELEGRAM = "Файл больше 20 МБ: Telegram не позволяет боту скачать такой файл. Пришлите файл поменьше."
RESULT_TOO_BIG = "Результат получился больше 50 МБ — Telegram не позволяет боту отправить такой файл. Попробуйте файл покороче."
BUSY = "Предыдущий файл ещё обрабатывается. Подождите, пожалуйста, и отправьте следующий после результата."

DOWNLOADING = "Принял файл, загружаю…"
QUEUED = "Файл загружен, задача в очереди…"
RUNNING = "Обрабатываю, это может занять некоторое время…"
DONE = "Готово!"
DECLINED = "Хорошо, GIF не обрабатываю. Можете прислать другой файл."
CONFIRM_EXPIRED = "Этот запрос устарел или уже обработан. Отправьте файл заново."
BTN_YES = "Да, первые {seconds:g} с"
BTN_NO = "Нет, отмена"
BTN_VIDEO = "Видео"
BTN_GIF = "GIF"
BTN_STANDARD = "Standard"
BTN_DETAILED = "Detailed"
OUTPUT_QUESTION = (
    "Как отправить результат?\n"
    "• Видео — обычное видео со звуком;\n"
    "• GIF — анимация без звука, не длиннее 5 секунд."
)
MODE_QUESTION = (
    "Выберите детализацию:\n"
    "• Standard — быстрее и легче;\n"
    "• Detailed — больше деталей, дольше обработка.\n"
    "Выбор действует только для этого файла."
)


def confirm_question(seconds: float) -> str:
    return (f"Этот GIF длиннее {seconds:g} с. Обработать только первые {seconds:g} секунд?")


GENERIC_ERROR = "Не удалось обработать файл. Попробуйте ещё раз позже."
SERVICE_UNAVAILABLE = "Сервис обработки сейчас недоступен. Попробуйте позже."
DOWNLOAD_FAILED = "Не удалось скачать файл из Telegram. Попробуйте отправить его ещё раз."
TIMEOUT = "Обработка заняла слишком много времени. Попробуйте файл поменьше или позже."
STORAGE_FULL = "На сервере сейчас недостаточно свободного места. Попробуйте чуть позже."
QUEUE_FULL = "Сервер сейчас занят: очередь обработки заполнена. Попробуйте отправить файл чуть позже."
TOO_MANY_JOBS = "Для этого файла уже идёт обработка. Дождитесь результата."
SERVER_BUSY = "Сервер сейчас занят загрузкой и выдачей файлов. Попробуйте через минуту."

# Ошибки Backend при загрузке и создании задачи (по коду из ответа API).
BACKEND_ERRORS = {
    "file_too_large": "Файл слишком большой для обработки.",
    "unsupported_format": UNSUPPORTED,
    "invalid_file": "Файл повреждён или не соответствует своему формату.",
    "animated_image_not_supported": "Анимированные PNG и WEBP не поддерживаются. Пришлите анимацию как GIF или MP4.",
    "image_too_large": "Изображение слишком большое (разрешение выше допустимого).",
    "video_too_long": "Видео слишком длинное: максимум 30 секунд.",
    "missing_file": GENERIC_ERROR,
    "invalid_request": GENERIC_ERROR,
    "upload_not_found": GENERIC_ERROR,
    "truncation_required": "GIF длиннее 5 секунд: для обработки нужно согласие на обрезку.",
    "video_check_unavailable": SERVICE_UNAVAILABLE,
    "storage_error": SERVICE_UNAVAILABLE,
    "backend_unavailable": SERVICE_UNAVAILABLE,
    "insufficient_storage": STORAGE_FULL,
    "queue_full": QUEUE_FULL,
    "too_many_jobs": TOO_MANY_JOBS,
    "upload_busy": SERVER_BUSY,
    "download_busy": SERVER_BUSY,
}

# Ошибки обработки (error_code завершившейся с ошибкой задачи).
JOB_ERRORS = {
    "video_too_long": BACKEND_ERRORS["video_too_long"],
    "truncation_required": BACKEND_ERRORS["truncation_required"],
    "invalid_image": BACKEND_ERRORS["invalid_file"],
    "unsupported_format": UNSUPPORTED,
    "file_not_found": "Загруженный файл уже недоступен. Отправьте его заново.",
    "out_of_memory": "Файлу не хватило памяти для обработки. Попробуйте файл поменьше.",
    "worker_interrupted": "Обработка была прервана перезапуском сервиса. Отправьте файл заново.",
    "font_error": SERVICE_UNAVAILABLE,
    "job_timeout": TIMEOUT,
    "media_error": "Не удалось обработать видео. Проверьте, что файл не повреждён, и попробуйте снова.",
}


def backend_error_text(code: str) -> str:
    return BACKEND_ERRORS.get(code, GENERIC_ERROR)


def job_error_text(code: str | None) -> str:
    return JOB_ERRORS.get(code or "", GENERIC_ERROR)
