"""Хранилище задач конвертации в SQLite (стандартный sqlite3, без ORM).

Хранит только записи о задачах: конвертацию не запускает. Соединение открывается на каждую операцию
и сразу закрывается, поэтому хранилище безопасно вызывать из потоков (asyncio.to_thread), а записи
переживают перезапуск Backend.
"""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

STATUS_QUEUED = "queued"
JOB_STATUSES = (STATUS_QUEUED, "running", "completed", "failed", "cancelled")   # на этом этапе создаётся только queued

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
    error_code       TEXT
)
"""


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


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _job(row: sqlite3.Row) -> Job:
    return Job(job_id=row["job_id"], upload_id=row["upload_id"], status=row["status"], file_type=row["file_type"],
               format=row["format"], mode=row["mode"],
               keep_audio=None if row["keep_audio"] is None else bool(row["keep_audio"]),
               confirm_truncate=bool(row["confirm_truncate"]), created_at=row["created_at"],
               updated_at=row["updated_at"], result_path=row["result_path"], error_code=row["error_code"])


class JobStore:
    def __init__(self, database_path: Path) -> None:
        self._path = Path(database_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def init(self) -> None:
        """Создаёт директорию базы и таблицу (если их ещё нет). Существующие записи не затрагиваются."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(_SCHEMA)

    def create(self, *, upload_id: str, file_type: str, format: str, mode: str, keep_audio: bool | None,
               confirm_truncate: bool) -> Job:
        """Добавляет задачу со статусом queued и возвращает сохранённую запись."""
        now = _now()
        job_id = uuid.uuid4().hex
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO jobs (job_id, upload_id, status, file_type, format, mode, keep_audio, confirm_truncate,"
                " created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, upload_id, STATUS_QUEUED, file_type, format, mode,
                 None if keep_audio is None else int(keep_audio), int(confirm_truncate), now, now))
        return Job(job_id, upload_id, STATUS_QUEUED, file_type, format, mode, keep_audio, confirm_truncate,
                   now, now, None, None)

    def get(self, job_id: str) -> Job | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _job(row) if row else None
