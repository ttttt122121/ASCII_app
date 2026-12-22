"""Хранилище задач конвертации в SQLite (стандартный sqlite3, без ORM).

Хранит только записи о задачах: конвертацию не запускает. Соединение открывается на каждую операцию
и сразу закрывается, поэтому хранилище безопасно вызывать из потоков (asyncio.to_thread и Worker), а записи
переживают перезапуск Backend. Смену статусов queued -> running -> completed | failed выполняют методы
claim_next / complete / fail; каждый из них - одна короткая транзакция SQLite.
"""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
JOB_STATUSES = (STATUS_QUEUED, STATUS_RUNNING, STATUS_COMPLETED, STATUS_FAILED, "cancelled")   # cancelled пока не выставляется
ERROR_WORKER_INTERRUPTED = "worker_interrupted"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id           TEXT PRIMARY KEY,
    upload_id        TEXT NOT NULL,
    status           TEXT NOT NULL,
    file_type        TEXT NOT NULL,          -- image | animation | video
    format           TEXT NOT NULL,          -- jpeg | png | webp | gif | mp4
    mode             TEXT NOT NULL,          -- фактически применяемый режим: standard | detailed
    keep_audio       INTEGER,                -- только для MP4 (0/1), иначе NULL
    confirm_truncate INTEGER NOT NULL,       -- 1: обрезка GIF подтверждена и нужна
    created_at       TEXT NOT NULL,          -- UTC, ISO 8601
    updated_at       TEXT NOT NULL,
    result_path      TEXT,
    error_code       TEXT,
    finished_at      TEXT,                   -- UTC: когда задача стала completed/failed (отсчёт сроков хранения файлов)
    result_deleted_at TEXT                   -- UTC: когда файлы задачи удалены очисткой (запись остаётся)
)
"""
_NEW_COLUMNS = ("finished_at", "result_deleted_at")     # добавляются в базы, созданные до появления очистки файлов


class JobLimitError(Exception):
    """Новую задачу нельзя принять из-за лимита активных задач (queued + running)."""

    code = "job_limit"

    def __init__(self, limit: int) -> None:
        super().__init__(f"{self.code}: лимит {limit}")
        self.limit = limit


class QueueFullError(JobLimitError):
    """Всего активных задач уже не меньше max_pending."""

    code = "queue_full"


class TooManyJobsError(JobLimitError):
    """Для этой загрузки активных задач уже не меньше max_per_upload."""

    code = "too_many_jobs"


@dataclass(frozen=True)
class Job:
    job_id: str
    upload_id: str
    status: str
    file_type: str
    format: str
    mode: str
    keep_audio: bool | None
    confirm_truncate: bool
    created_at: str
    updated_at: str
    result_path: str | None
    error_code: str | None
    finished_at: str | None = None
    result_deleted_at: str | None = None

    @property
    def finish_time(self) -> str:
        """Момент завершения; у записей старой базы finished_at нет - берётся updated_at."""
        return self.finished_at or self.updated_at


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _job(row: sqlite3.Row) -> Job:
    return Job(job_id=row["job_id"], upload_id=row["upload_id"], status=row["status"], file_type=row["file_type"],
               format=row["format"], mode=row["mode"],
               keep_audio=None if row["keep_audio"] is None else bool(row["keep_audio"]),
               confirm_truncate=bool(row["confirm_truncate"]), created_at=row["created_at"],
               updated_at=row["updated_at"], result_path=row["result_path"], error_code=row["error_code"],
               finished_at=row["finished_at"] if "finished_at" in row.keys() else None,
               result_deleted_at=row["result_deleted_at"] if "result_deleted_at" in row.keys() else None)


class JobStore:
    def __init__(self, database_path: Path) -> None:
        self._path = Path(database_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def init(self) -> None:
        """Создаёт директорию базы и таблицу (если их ещё нет), добавляет недостающие колонки в старую базу.
        Существующие записи не затрагиваются."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(_SCHEMA)
            have = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
            for column in _NEW_COLUMNS:
                if column not in have:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {column} TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_upload_id ON jobs (upload_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs (status, created_at)")

    def create(self, *, upload_id: str, file_type: str, format: str, mode: str, keep_audio: bool | None,
               confirm_truncate: bool, max_pending: int | None = None, max_per_upload: int | None = None) -> Job:
        """Добавляет задачу со статусом queued и возвращает сохранённую запись.

        max_pending / max_per_upload (необязательные): лимиты активных задач (queued + running) - всего и для
        этой загрузки; при превышении QueueFullError / TooManyJobsError, задача не создаётся. Подсчёт и вставка
        выполняются в одной транзакции BEGIN IMMEDIATE (блокировка записи берётся до подсчёта), поэтому
        параллельные запросы не могут вместе превысить лимит.
        """
        now = _now()
        job_id = uuid.uuid4().hex
        conn = sqlite3.connect(self._path, timeout=10.0, isolation_level=None)      # транзакциями управляем сами
        with closing(conn):
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._enforce_limits(conn, upload_id, max_pending, max_per_upload)
                conn.execute(
                    "INSERT INTO jobs (job_id, upload_id, status, file_type, format, mode, keep_audio, confirm_truncate,"
                    " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (job_id, upload_id, STATUS_QUEUED, file_type, format, mode,
                     None if keep_audio is None else int(keep_audio), int(confirm_truncate), now, now))
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        return Job(job_id, upload_id, STATUS_QUEUED, file_type, format, mode, keep_audio, confirm_truncate,
                   now, now, None, None)

    @staticmethod
    def _enforce_limits(conn: sqlite3.Connection, upload_id: str, max_pending: int | None,
                        max_per_upload: int | None) -> None:
        active = (STATUS_QUEUED, STATUS_RUNNING)
        if max_pending is not None:
            total = conn.execute("SELECT COUNT(*) FROM jobs WHERE status IN (?, ?)", active).fetchone()[0]
            if total >= max_pending:
                raise QueueFullError(max_pending)
        if max_per_upload is not None:
            own = conn.execute("SELECT COUNT(*) FROM jobs WHERE upload_id = ? AND status IN (?, ?)",
                               (upload_id, *active)).fetchone()[0]
            if own >= max_per_upload:
                raise TooManyJobsError(max_per_upload)

    def count_active(self) -> int:
        """Число задач queued + running."""
        with closing(self._connect()) as conn:
            return conn.execute("SELECT COUNT(*) FROM jobs WHERE status IN (?, ?)",
                                (STATUS_QUEUED, STATUS_RUNNING)).fetchone()[0]

    def check_limits(self, upload_id: str, max_pending: int | None, max_per_upload: int | None) -> None:
        """Предварительная (не атомарная) проверка лимитов: чтобы отказать до тяжёлой проверки файла.
        Окончательное решение принимает create()."""
        with closing(self._connect()) as conn:
            self._enforce_limits(conn, upload_id, max_pending, max_per_upload)

    def get(self, job_id: str) -> Job | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _job(row) if row else None

    def for_upload(self, upload_id: str) -> list[Job]:
        """Все задачи, созданные для этой загрузки (в любом статусе)."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM jobs WHERE upload_id = ?", (upload_id,)).fetchall()
        return [_job(row) for row in rows]

    def pending_cleanup(self) -> list[Job]:
        """Завершённые задачи (не queued/running), файлы которых ещё не удалены очисткой."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM jobs WHERE status NOT IN (?, ?) AND result_deleted_at IS NULL",
                                (STATUS_QUEUED, STATUS_RUNNING)).fetchall()
        return [_job(row) for row in rows]

    def mark_files_deleted(self, job_id: str) -> bool:
        """Запоминает, что файлы завершённой задачи удалены. Запись задачи остаётся в базе."""
        with closing(self._connect()) as conn, conn:
            return conn.execute("UPDATE jobs SET result_deleted_at = ? WHERE job_id = ? AND status NOT IN (?, ?)",
                                (_now(), job_id, STATUS_QUEUED, STATUS_RUNNING)).rowcount > 0

    def claim_next(self) -> Job | None:
        """Атомарно забирает самую раннюю задачу queued и переводит её в running; None, если очереди нет.

        BEGIN IMMEDIATE берёт блокировку записи до чтения, поэтому две конкурирующие попытки (даже из разных
        соединений) не получат одну и ту же задачу; условие status = 'queued' в UPDATE - дополнительная страховка.
        """
        conn = sqlite3.connect(self._path, timeout=10.0, isolation_level=None)      # транзакциями управляем сами
        conn.row_factory = sqlite3.Row
        with closing(conn):
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute("SELECT * FROM jobs WHERE status = ? ORDER BY created_at, rowid LIMIT 1",
                                   (STATUS_QUEUED,)).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None
                now = _now()
                claimed = conn.execute("UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ? AND status = ?",
                                       (STATUS_RUNNING, now, row["job_id"], STATUS_QUEUED)).rowcount
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        return replace(_job(row), status=STATUS_RUNNING, updated_at=now) if claimed else None

    def complete(self, job_id: str, result_path: str) -> bool:
        """running -> completed с путём результата. False, если задача уже не в статусе running."""
        return self._finish(job_id, STATUS_COMPLETED, result_path, None)

    def fail(self, job_id: str, error_code: str) -> bool:
        """running -> failed с машинным кодом ошибки (без текста исключений). False, если задача не running."""
        return self._finish(job_id, STATUS_FAILED, None, error_code)

    def _finish(self, job_id: str, status: str, result_path: str | None, error_code: str | None) -> bool:
        with closing(self._connect()) as conn, conn:
            now = _now()
            return conn.execute(
                "UPDATE jobs SET status = ?, result_path = ?, error_code = ?, updated_at = ?, finished_at = ? "
                "WHERE job_id = ? AND status = ?",
                (status, result_path, error_code, now, now, job_id, STATUS_RUNNING)).rowcount > 0

    def fail_interrupted(self) -> int:
        """Все running (остались от прошлого процесса) -> failed с кодом worker_interrupted; возвращает их число.
        Вызывать только при старте, пока Worker ещё не запущен. Автоматического перезапуска нет."""
        with closing(self._connect()) as conn, conn:
            now = _now()
            return conn.execute(
                "UPDATE jobs SET status = ?, error_code = ?, updated_at = ?, finished_at = ? WHERE status = ?",
                (STATUS_FAILED, ERROR_WORKER_INTERRUPTED, now, now, STATUS_RUNNING)).rowcount
