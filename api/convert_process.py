"""Конвертация в отдельном дочернем процессе с общим сроком.

ProcessConverter.convert() повторяет ConversionService.convert(), поэтому Worker работает с ним без изменений.
Дочерний процесс (python -m api.convert_process) получает параметры JSON-объектом через stdin, выполняет
ConversionService.convert() и пишет результат или код ошибки в JSON-файл. Если он не уложился в срок,
завершается всё дерево процессов (вместе с FFmpeg), каталог результата удаляется, ошибка - job_timeout.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path

from engine.config import PROJECT_ROOT, STANDARD
from engine.service import ConversionError, ConversionResult, ConversionService, InputKind, ResultType

logger = logging.getLogger("ascii_api")

WORK_DIR_NAME = ".work"          # внутри корня задач: служебные файлы процессов; чистит api.storage
ERROR_TIMEOUT = "job_timeout"
ERROR_INTERNAL = "internal_error"
ORPHAN_GRACE_SECONDS = 30.0      # запас самозавершения дочернего процесса, если Backend уже не может его остановить
LOG_TAIL_BYTES = 4000
_JOB_ID = re.compile(r"^[0-9a-f]{32}$")


def _group_options() -> dict:
    """Отдельная группа процессов: Ctrl+C в консоли Backend не прерывает конвертацию, а на POSIX
    всё дерево можно завершить одним сигналом."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _kill_tree(pid: int) -> None:
    """Принудительно завершает процесс pid и всех его потомков."""
    try:
        if os.name == "nt":
            taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
            done = subprocess.run([str(taskkill), "/F", "/T", "/PID", str(pid)], stdin=subprocess.DEVNULL,
                                  capture_output=True, timeout=30)
            if done.returncode != 0:
                logger.warning("taskkill для процесса %d вернул код %d", pid, done.returncode)
        else:
            os.killpg(pid, signal.SIGKILL)          # pid - лидер своей группы (start_new_session)
    except ProcessLookupError:
        pass                                        # группа уже пуста
    except (OSError, subprocess.TimeoutExpired):
        logger.exception("Не удалось завершить дерево процессов %d", pid)


def _stop(proc: subprocess.Popen) -> None:
    _kill_tree(proc.pid)                            # пока родитель жив: taskkill /T ищет потомков по нему
    try:
        proc.kill()                                 # страховка, если дерево завершить не удалось
        proc.wait(timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        logger.error("Процесс конвертации %d не завершился", proc.pid)


def _remove_dir(path: Path) -> None:
    """Удаляет каталог задачи; Windows освобождает файлы убитых процессов не мгновенно."""
    for _ in range(20):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.25)
    logger.warning("Не удалось удалить каталог задачи: %s", path)


def _log_tail(path: Path, level: int) -> None:
    try:
        text = path.read_bytes()[-LOG_TAIL_BYTES:].decode("utf-8", errors="replace").strip()
    except OSError:
        return
    if text:
        logger.log(level, "Вывод процесса конвертации:\n%s", text)


def _read_result(path: Path, returncode: int) -> ConversionResult:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data["ok"]:
            raise ConversionError(data["code"], data["message"], data["details"])
        return ConversionResult(
            output_path=Path(data["output_path"]), result_type=ResultType(data["result_type"]),
            input_kind=InputKind(data["input_kind"]), mode=data["mode"], job_id=data["job_id"],
            job_dir=Path(data["job_dir"]), elapsed=data["elapsed"], metadata=data["metadata"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConversionError(ERROR_INTERNAL,
                              f"Процесс конвертации завершился без результата (код {returncode}).") from exc


class ProcessConverter:
    """Запускает каждую конвертацию в новом процессе и не даёт ей работать дольше timeout секунд."""

    def __init__(self, output_root: Path, timeout: float) -> None:
        self._root = Path(output_root).resolve()
        self._timeout = timeout

    def convert(self, input_path: Path, mode: str = STANDARD, *, keep_audio: bool = True,
                allow_truncation: bool = False, job_id: str | None = None,
                animation: bool = False) -> ConversionResult:
        job_id = job_id or uuid.uuid4().hex
        job_dir = self._root / job_id
        # удалять после сбоя можно только каталог этой задачи: внутри корня и не существовавший до запуска
        owns_dir = job_dir.resolve().parent == self._root and not job_dir.exists()

        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(PROJECT_ROOT), env.get("PYTHONPATH"))))

        # Служебные файлы лежат в корне задач и носят имя задачи: после аварийного завершения Backend их находит очистка.
        work_dir = self._root / WORK_DIR_NAME
        try:
            work_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ConversionError("io_error", f"Не удалось создать рабочий каталог: {exc}") from exc
        prefix = f"{job_id}_" if _JOB_ID.fullmatch(job_id) else "ascii_job_"
        with tempfile.TemporaryDirectory(prefix=prefix, dir=work_dir, ignore_cleanup_errors=True) as tmp:
            result_file, log_file = Path(tmp) / "result.json", Path(tmp) / "convert.log"
            request = json.dumps({
                "input_path": str(Path(input_path).resolve()), "output_root": str(self._root), "mode": mode,
                "keep_audio": keep_audio, "allow_truncation": allow_truncation, "job_id": job_id,
                "animation": animation, "result_file": str(result_file),
                "self_destruct_seconds": self._timeout + ORPHAN_GRACE_SECONDS,
            }).encode("utf-8")
            succeeded = False
            with open(log_file, "wb") as log:
                try:
                    proc = subprocess.Popen([sys.executable, "-m", "api.convert_process"], stdin=subprocess.PIPE,
                                            stdout=subprocess.DEVNULL, stderr=log, env=env, **_group_options())
                except OSError as exc:
                    raise ConversionError(ERROR_INTERNAL, f"Не удалось запустить процесс конвертации: {exc}") from exc
                try:
                    try:
                        proc.communicate(request, timeout=self._timeout)
                    except subprocess.TimeoutExpired:
                        raise ConversionError(ERROR_TIMEOUT,
                                              f"Конвертация не уложилась в отведённые {self._timeout:g} с.",
                                              {"timeout_seconds": self._timeout}) from None
                    result = _read_result(result_file, proc.returncode)
                    succeeded = True
                    return result
                finally:
                    if proc.poll() is None:
                        _stop(proc)
                    elif not succeeded and os.name != "nt":
                        _kill_tree(proc.pid)        # процесс упал сам: могли остаться его потомки
                    if not succeeded and owns_dir:
                        _remove_dir(job_dir)
                    _log_tail(log_file, logging.DEBUG if succeeded else logging.WARNING)


# ----------------------------------------------------------------------------- дочерний процесс


def _self_destruct() -> None:
    """Backend не остановил процесс в срок (например, сам был аварийно завершён): уходим вместе с FFmpeg."""
    _kill_tree(os.getpid())
    os._exit(3)


def main() -> int:
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    watchdog = threading.Timer(request["self_destruct_seconds"], _self_destruct)
    watchdog.daemon = True
    watchdog.start()

    service = ConversionService(Path(request["output_root"]),
                                log=lambda message: print(message, file=sys.stderr, flush=True))
    try:
        res = service.convert(
            Path(request["input_path"]), request["mode"], keep_audio=request["keep_audio"],
            allow_truncation=request["allow_truncation"], job_id=request["job_id"], animation=request["animation"])
        reply = {"ok": True, "output_path": str(res.output_path), "result_type": res.result_type.value,
                 "input_kind": res.input_kind.value, "mode": res.mode, "job_id": res.job_id,
                 "job_dir": str(res.job_dir), "elapsed": res.elapsed, "metadata": res.metadata}
    except ConversionError as err:
        print(f"{err.code}: {err}", file=sys.stderr)
        reply = {"ok": False, "code": err.code, "message": str(err), "details": err.details}
    except Exception as exc:
        traceback.print_exc()
        reply = {"ok": False, "code": ERROR_INTERNAL, "message": str(exc), "details": {}}
    Path(request["result_file"]).write_text(json.dumps(reply, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
