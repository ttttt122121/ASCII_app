"""Фоновый Worker: берёт задачи queued из SQLite и обрабатывает их через ConversionService.

Один Worker в одном потоке и один процесс Backend: задачи выполняются строго по очереди (по времени создания).
Worker не меняет HTTP-контракты и алгоритмы движка. В API и в базу попадают только машинные коды ошибок:
текст внутренних исключений пишется только в лог.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from engine.service import ConversionError, ConversionService

from . import uploads
from .jobs import ERROR_WORKER_INTERRUPTED, Job, JobStore

logger = logging.getLogger("ascii_api")

POLL_SECONDS = 1.0
ERROR_INTERNAL = "internal_error"
ERROR_FILE_NOT_FOUND = "file_not_found"     # тот же код, что у ConversionError: исходного файла загрузки уже нет


class Worker:
    def __init__(self, store: JobStore, service: ConversionService, upload_root: Path,
                 poll_seconds: float = POLL_SECONDS) -> None:
        self._store = store
        self._service = service
        self._upload_root = Path(upload_root)
        self._poll = poll_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Переводит оставшиеся от прошлого процесса running в failed (worker_interrupted) и запускает поток."""
        if self._thread is not None:
            raise RuntimeError("Worker уже запущен.")
        interrupted = self._store.fail_interrupted()
        if interrupted:
            logger.warning("Прерванных задач после прошлого запуска: %d (статус failed, %s)",
                           interrupted, ERROR_WORKER_INTERRUPTED)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="ascii-worker")
        self._thread.start()
        logger.info("Worker запущен")

    def stop(self) -> None:
        """Новые задачи больше не берутся; блокируется, пока не завершится текущая обработка."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join()
            logger.info("Worker остановлен")

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._store.claim_next()
            except Exception:
                logger.exception("Worker: не удалось прочитать очередь")
                job = None
            if job is None:
                self._stop.wait(self._poll)
                continue
            self._process(job)

    def _process(self, job: Job) -> None:
        logger.info("Задача %s: обработка (%s, %s)", job.job_id, job.file_type, job.mode)
        result_path: str | None = None
        error_code: str | None = None
        try:
            found = uploads.find_upload(self._upload_root, job.upload_id)
            if found is None:
                error_code = ERROR_FILE_NOT_FOUND
            else:
                extra = {"animation": True} if job.file_type == "animation" and job.format == "mp4" else {}
                result = self._service.convert(
                    found[0], job.mode, keep_audio=True if job.keep_audio is None else job.keep_audio,
                    allow_truncation=job.confirm_truncate, job_id=job.job_id, **extra)
                result_path = str(result.output_path)
        except ConversionError as err:
            error_code = err.code
            logger.warning("Задача %s: ошибка конвертации %s: %s", job.job_id, err.code, err)
        except Exception:
            error_code = ERROR_INTERNAL
            logger.exception("Задача %s: непредвиденная ошибка", job.job_id)

        try:
            if error_code is None:
                saved = self._store.complete(job.job_id, result_path)
            else:
                saved = self._store.fail(job.job_id, error_code)
            if not saved:
                logger.error("Задача %s: статус уже не running, результат не записан", job.job_id)
            elif error_code is None:
                logger.info("Задача %s: завершена", job.job_id)
            else:
                logger.info("Задача %s: failed (%s)", job.job_id, error_code)
        except Exception:
            # Запись не удалась: задача останется running и при следующем запуске станет worker_interrupted.
            logger.exception("Задача %s: не удалось сохранить итоговый статус", job.job_id)
