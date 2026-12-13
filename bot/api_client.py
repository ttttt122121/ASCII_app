"""HTTP-клиент Backend ASCII_app (aiohttp): загрузка, задачи, скачивание результата.

Все вызовы асинхронные и не блокируют event loop; файлы передаются потоком (с диска на диск), а не целиком в памяти.
Ошибки сводятся к BackendError с машинным кодом: тексты ответов Backend пользователю не показываются.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import aiohttp

CHUNK_BYTES = 256 * 1024
JSON_TIMEOUT = aiohttp.ClientTimeout(total=30)
TRANSFER_TIMEOUT = aiohttp.ClientTimeout(total=None, connect=10, sock_read=120)    # файлы: без общего лимита времени

UNAVAILABLE = "backend_unavailable"
BAD_RESPONSE = "bad_response"


class BackendError(Exception):
    """code - машинный код Backend (например, file_too_large) либо backend_unavailable / bad_response."""

    def __init__(self, code: str, status: int | None = None, details: dict | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.status = status
        self.details = details or {}


def _error_from(status: int, data: object) -> BackendError:
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict) and isinstance(error.get("code"), str):
        details = error.get("details")
        return BackendError(error["code"], status, details if isinstance(details, dict) else None)
    return BackendError(BAD_RESPONSE, status)


class BackendClient:
    def __init__(self, base_url: str) -> None:
        self._base = base_url.rstrip("/")
        self._session = aiohttp.ClientSession()

    async def close(self) -> None:
        await self._session.close()

    async def _json(self, method: str, path: str, **kwargs) -> dict:
        kwargs.setdefault("timeout", JSON_TIMEOUT)
        try:
            async with self._session.request(method, self._base + path, **kwargs) as resp:
                try:
                    data = await resp.json(content_type=None)
                except ValueError:
                    data = None
                if resp.status >= 400:
                    raise _error_from(resp.status, data)
                if not isinstance(data, dict):
                    raise BackendError(BAD_RESPONSE, resp.status)
                return data
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise BackendError(UNAVAILABLE) from exc

    async def ping(self) -> bool:
        try:
            return (await self._json("GET", "/health")).get("status") == "ok"
        except BackendError:
            return False

    async def upload(self, path: Path, filename: str) -> dict:
        """POST /uploads (multipart, поле file); файл читается с диска потоком. Возвращает JSON загрузки."""
        with path.open("rb") as fh:
            form = aiohttp.FormData()
            form.add_field("file", fh, filename=filename, content_type="application/octet-stream")
            return await self._json("POST", "/uploads", data=form, timeout=TRANSFER_TIMEOUT)

    async def create_job(self, upload_id: str, *, mode: str = "standard", keep_audio: bool = True,
                         confirm_truncate: bool = False) -> dict:
        return await self._json("POST", "/jobs", json={"upload_id": upload_id, "mode": mode,
                                                        "keep_audio": keep_audio, "confirm_truncate": confirm_truncate})

    async def get_job(self, job_id: str) -> dict:
        return await self._json("GET", f"/jobs/{job_id}")

    async def download_result(self, job_id: str, dest: Path) -> str:
        """GET /jobs/{id}/result потоком в файл dest; возвращает MIME-тип (image/png или video/mp4)."""
        try:
            async with self._session.get(f"{self._base}/jobs/{job_id}/result", timeout=TRANSFER_TIMEOUT) as resp:
                if resp.status >= 400:
                    try:
                        data = await resp.json(content_type=None)
                    except ValueError:
                        data = None
                    raise _error_from(resp.status, data)
                media_type = resp.content_type
                with dest.open("wb") as out:
                    async for chunk in resp.content.iter_chunked(CHUNK_BYTES):
                        await asyncio.to_thread(out.write, chunk)
                return media_type
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise BackendError(UNAVAILABLE) from exc
