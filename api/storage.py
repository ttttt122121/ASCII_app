"""Жизненный цикл файлов (автоматическая очистка) и защита диска.

Управляются только два корня и только файлы с именами, которые создаёт сам Backend:
  <upload_root>/<upload_id>.<jpg|png|webp|gif|mp4>   загрузки, <upload_root>/.<uuid>.partial   недозагруженные файлы;
  <output_root>/<job_id>/                            каталоги результатов, <output_root>/.work/   служебные файлы процессов.
Всё остальное (в том числе любые файлы в корне output/, база SQLite, чужие файлы в этих корнях) не удаляется никогда.
Записи задач в SQLite остаются после удаления файлов.

Правила: загрузка без задач - upload_ttl_seconds; исходник - source_ttl_seconds после завершения ВСЕХ его задач (пока есть
queued/running, он не трогается); успешный результат - result_ttl_seconds после завершения задачи; файлы неудачных задач
- сразу (для задач, прерванных аварийным завершением Backend, - когда осиротевший процесс точно завершился);
.partial и служебные файлы - по возрасту partial_max_age_seconds, если задача не активна. Файл, который не удалось удалить
(на Windows его держит процесс), остаётся и удаляется при одном из следующих проходов.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import uploads
from .config import Settings
from .convert_process import ORPHAN_GRACE_SECONDS, WORK_DIR_NAME
from .jobs import ERROR_WORKER_INTERRUPTED, STATUS_COMPLETED, STATUS_QUEUED, STATUS_RUNNING, Job, JobStore

logger = logging.getLogger("ascii_api")

MiB = 1024 * 1024
RETRY_ATTEMPTS = 3
RETRY_DELAY = 0.2                 # короткие повторы удаления; дальше повторит следующий проход
USAGE_CACHE_SECONDS = 5.0
INTERRUPTED_MARGIN_SECONDS = 30.0

_ID = uploads.UPLOAD_ID_RE
_UPLOAD_FILE = re.compile(r"^[0-9a-f]{32}\.(?:%s)$" % "|".join(sorted(set(uploads.EXTENSIONS.values()))))
_PARTIAL_FILE = re.compile(r"^\.[0-9a-f]{32}\.partial$")
_WORK_ENTRY = re.compile(r"^([0-9a-f]{32})_")


class InsufficientStorage(Exception):
    """Не хватает места: новую загрузку или задачу принимать нельзя."""


@dataclass
class SweepStats:
    jobs: int = 0            # каталоги завершённых задач
    uploads: int = 0         # загрузки (исходники)
    partials: int = 0        # брошенные .partial
    orphans: int = 0         # каталоги результатов без записи в базе
    work: int = 0            # служебные каталоги процессов
    failed: int = 0          # не удалось удалить (будет повтор)

    @property
    def removed(self) -> int:
        return self.jobs + self.uploads + self.partials + self.orphans + self.work


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()


def _is_link(path: str | os.PathLike) -> bool:
    return os.path.islink(path) or getattr(os.path, "isjunction", lambda p: False)(path)


def _newest_mtime(path: Path) -> float:
    newest = 0.0
    for current, dirs, files in os.walk(path, followlinks=False):
        for name in [current, *(os.path.join(current, n) for n in dirs + files)]:
            try:
                newest = max(newest, os.lstat(name).st_mtime)
            except OSError:
                pass
    return newest


def _tree_size(path: Path) -> int:
    total = 0
    for current, _, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                total += os.lstat(os.path.join(current, name)).st_size
            except OSError:
                pass
    return total


def _nearest_existing(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


class StorageManager:
    def __init__(self, settings: Settings, store: JobStore) -> None:
        self._store = store
        self._upload_root = Path(settings.upload_root)
        self._output_root = Path(settings.output_root)
        self._upload_ttl = settings.upload_ttl_seconds
        self._source_ttl = settings.source_ttl_seconds
        self._result_ttl = settings.result_ttl_seconds
        self._partial_age = settings.partial_max_age_seconds
        self._interval = settings.cleanup_interval_seconds
        self._min_free = int(settings.min_free_disk_mb * MiB)
        self._max_storage = int(settings.max_storage_mb * MiB)
        # Осиротевший процесс конвертации самозавершается через срок задачи + ORPHAN_GRACE_SECONDS после своего старта.
        self._orphan_delay = settings.job_timeout_seconds + ORPHAN_GRACE_SECONDS + INTERRUPTED_MARGIN_SECONDS
        self.lock = threading.Lock()            # создание задачи и удаление загрузки не пересекаются
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._usage: tuple[float, int] | None = None
        self._usage_lock = threading.Lock()
        self._warned: set[str] = set()

    # ------------------------------------------------------------------ периодическая очистка

    def start(self) -> None:
        """Первый проход выполняется сразу (восстановление после аварийного завершения), затем раз в интервал."""
        if self._thread is not None:
            raise RuntimeError("Очистка файлов уже запущена.")
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="ascii-storage", daemon=True)
        self._thread.start()
        logger.info("Очистка файлов запущена (интервал %g с)", self._interval)

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=60)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.sweep()
            except Exception:
                logger.exception("Очистка файлов: непредвиденная ошибка прохода")
            self._stop.wait(self._interval)

    def sweep(self, now: float | None = None) -> SweepStats:
        """Один проход очистки. now - момент отсчёта сроков (по умолчанию текущее время; параметр нужен тестам)."""
        now = time.time() if now is None else now
        stats = SweepStats()
        for step in (self._sweep_jobs, self._sweep_orphan_dirs, self._sweep_work_dirs, self._sweep_uploads):
            try:
                step(now, stats)
            except Exception:
                logger.exception("Очистка файлов: ошибка шага %s", step.__name__)
        with self._usage_lock:
            self._usage = None
        if stats.removed:
            logger.info("Очистка файлов: задачи %d, загрузки %d, .partial %d, без записи %d, служебные %d",
                        stats.jobs, stats.uploads, stats.partials, stats.orphans, stats.work)
        return stats

    def _released_at(self, job: Job) -> float:
        """Момент, начиная с которого процессы задачи точно не работают с её файлами."""
        moment = _epoch(job.finish_time)
        return moment + self._orphan_delay if job.error_code == ERROR_WORKER_INTERRUPTED else moment

    def _job_dir(self, job_id: str) -> Path | None:
        if not _ID.fullmatch(job_id):
            return None
        path = self._output_root / job_id
        if _is_link(path):
            logger.warning("Каталог задачи %s - ссылка, очистка его не трогает", job_id)
            return None
        return path

    def _sweep_jobs(self, now: float, stats: SweepStats) -> None:
        for job in self._store.pending_cleanup():
            ttl = self._result_ttl if job.status == STATUS_COMPLETED else 0.0
            if now < self._released_at(job) + ttl:
                continue
            path = self._job_dir(job.job_id)
            if path is not None and os.path.lexists(path):
                if not self._remove_tree(path):
                    stats.failed += 1
                    continue
                stats.jobs += 1
            self._store.mark_files_deleted(job.job_id)

    def _sweep_orphan_dirs(self, now: float, stats: SweepStats) -> None:
        """Каталоги с именем задачи, для которых в базе нет записи (например, базу пересоздали)."""
        for entry in self._scan(self._output_root):
            if not (_ID.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False)) or _is_link(entry.path):
                continue
            if self._store.get(entry.name) is None and now - _newest_mtime(Path(entry.path)) >= self._partial_age:
                self._count(self._remove_tree(Path(entry.path)), stats, "orphans")

    def _sweep_work_dirs(self, now: float, stats: SweepStats) -> None:
        work = self._output_root / WORK_DIR_NAME
        if _is_link(work):
            return
        for entry in self._scan(work):
            if not entry.is_dir(follow_symlinks=False) or _is_link(entry.path):
                continue
            age_limit = self._partial_age
            match = _WORK_ENTRY.match(entry.name)
            job = self._store.get(match.group(1)) if match else None
            if job is not None:
                if job.status in (STATUS_QUEUED, STATUS_RUNNING) or now < self._released_at(job):
                    continue
            elif not match:
                age_limit = max(self._partial_age, self._orphan_delay)    # имя без задачи: ждём и самозавершение процесса
            if now - _newest_mtime(Path(entry.path)) >= age_limit:
                self._count(self._remove_tree(Path(entry.path)), stats, "work")

    def _sweep_uploads(self, now: float, stats: SweepStats) -> None:
        for entry in self._scan(self._upload_root):
            try:
                self._sweep_upload_entry(entry, now, stats)
            except OSError:                      # файл исчез между сканированием и чтением: пропускаем
                continue

    def _sweep_upload_entry(self, entry: os.DirEntry, now: float, stats: SweepStats) -> None:
        if not entry.is_file(follow_symlinks=False):
            return
        mtime = entry.stat(follow_symlinks=False).st_mtime
        if _PARTIAL_FILE.fullmatch(entry.name):
            if now - mtime >= self._partial_age:
                self._count(self._remove_file(Path(entry.path)), stats, "partials")
        elif _UPLOAD_FILE.fullmatch(entry.name):
            upload_id = entry.name.split(".")[0]
            if not self._upload_due(upload_id, mtime, now):
                return
            with self.lock:                      # повторная проверка: задачу могли создать только что
                if self._upload_due(upload_id, mtime, now):
                    self._count(self._remove_file(Path(entry.path)), stats, "uploads")

    def _upload_due(self, upload_id: str, mtime: float, now: float) -> bool:
        jobs = self._store.for_upload(upload_id)
        if not jobs:
            return now - mtime >= self._upload_ttl
        if any(job.status in (STATUS_QUEUED, STATUS_RUNNING) for job in jobs):
            return False
        return now >= max(self._released_at(job) for job in jobs) + self._source_ttl

    # ------------------------------------------------------------------ безопасное удаление

    @staticmethod
    def _scan(root: Path) -> list[os.DirEntry]:
        try:
            with os.scandir(root) as it:
                return list(it)
        except (FileNotFoundError, NotADirectoryError):
            return []

    def _count(self, ok: bool, stats: SweepStats, field: str) -> None:
        if ok:
            setattr(stats, field, getattr(stats, field) + 1)
        else:
            stats.failed += 1

    def _remove_file(self, path: Path) -> bool:
        return self._retry(path, lambda: os.unlink(path))

    def _remove_tree(self, path: Path) -> bool:
        return self._retry(path, lambda: shutil.rmtree(path)) and not os.path.lexists(path)

    def _retry(self, path: Path, action: Callable[[], None]) -> bool:
        error: OSError | None = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                action()
                self._warned.discard(str(path))
                return True
            except FileNotFoundError:
                return True
            except OSError as exc:
                error = exc
                if attempt + 1 < RETRY_ATTEMPTS:
                    time.sleep(RETRY_DELAY)
        # Обычно файл занят процессом (Windows): повторим при следующем проходе, сообщение - один раз.
        level = logging.DEBUG if str(path) in self._warned else logging.WARNING
        self._warned.add(str(path))
        logger.log(level, "Не удалось удалить %s (%s), повтор при следующей очистке", path.name, error)
        return False

    # ------------------------------------------------------------------ защита диска

    def managed_bytes(self) -> int:
        """Суммарный размер управляемых файлов (загрузки и каталоги результатов); результат кэшируется на несколько секунд."""
        with self._usage_lock:
            if self._usage is not None and time.monotonic() - self._usage[0] < USAGE_CACHE_SECONDS:
                return self._usage[1]
        total = 0
        for entry in self._scan(self._upload_root):
            if entry.is_file(follow_symlinks=False) and (_UPLOAD_FILE.fullmatch(entry.name)
                                                         or _PARTIAL_FILE.fullmatch(entry.name)):
                total += entry.stat(follow_symlinks=False).st_size
        for entry in self._scan(self._output_root):
            if entry.is_dir(follow_symlinks=False) and not _is_link(entry.path) \
                    and (_ID.fullmatch(entry.name) or entry.name == WORK_DIR_NAME):
                total += _tree_size(Path(entry.path))
        with self._usage_lock:
            self._usage = (time.monotonic(), total)
        return total

    def ensure_upload_space(self, incoming_bytes: int) -> None:
        """InsufficientStorage, если новая загрузка не поместится. Ничего не удаляет. Вызывать вне event loop."""
        self._ensure(self._upload_root, incoming_bytes)

    def ensure_job_space(self) -> None:
        """InsufficientStorage, если места для результатов новой задачи нет. Вызывать вне event loop."""
        self._ensure(self._output_root, 0)

    def _ensure(self, root: Path, incoming: int) -> None:
        if self._max_storage:
            used = self.managed_bytes()
            if used + incoming > self._max_storage:
                logger.warning("Лимит хранилища исчерпан: занято %d МиБ из %d МиБ", used // MiB, self._max_storage // MiB)
                raise InsufficientStorage("storage quota")
        if self._min_free:
            try:
                free = shutil.disk_usage(_nearest_existing(root)).free
            except OSError:
                logger.warning("Не удалось определить свободное место на диске; проверка пропущена")
                return
            if free - incoming < self._min_free:
                logger.warning("Мало свободного места на диске: свободно %d МиБ, нужно не меньше %d МиБ",
                               free // MiB, (self._min_free + incoming) // MiB)
                raise InsufficientStorage("disk space")
