"""HTTP client the Streamlit UI uses to talk to the API (no Streamlit imports: testable).

The UI never touches the RAG internals; it only calls the API, sending the
X-API-Key automatically (the key stays on the server, never in the browser).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import httpx

END_USER_IP_HEADER = "X-End-User-IP"


@dataclass
class ApiError(Exception):
    """An API failure with a message that is safe and friendly to show."""

    status: int
    message: str
    retry_after: int | None = None

    def __str__(self) -> str:
        return self.message


def _retry_after(response: httpx.Response) -> int | None:
    value = response.headers.get("Retry-After", "")
    return int(value) if value.isdigit() else None


def _error_from(response: httpx.Response) -> ApiError:
    """Turn a non-2xx response into a friendly ApiError."""
    try:
        body = response.json()
    except ValueError:
        body = {}
    detail = body.get("detail") or body.get("answer") or ""
    retry = _retry_after(response)
    if response.status_code == 429:
        if "Daily limit" in str(body.get("answer", "")):
            return ApiError(429, body["answer"], retry)
        wait = f" Please wait {retry} seconds." if retry else " Please wait a moment."
        return ApiError(429, f"You're going a bit fast.{wait}", retry)
    if response.status_code == 401:
        return ApiError(401, "The UI could not authenticate with the API (check APP_API_KEY).")
    if response.status_code == 413:
        return ApiError(413, detail or "That file is too large.")
    if response.status_code == 422:
        errors = body.get("errors") or []
        msg = errors[0]["message"] if errors else "That request was not valid."
        return ApiError(422, msg.removeprefix("Value error, "))
    if 400 <= response.status_code < 500:
        return ApiError(response.status_code, detail or "The request was rejected.")
    if response.status_code == 503 and detail:
        return ApiError(503, detail)  # e.g. "The answer service is not configured ..."
    return ApiError(response.status_code, "The server had a problem. Please try again.")


class ApiClient:
    """Thin wrapper over the Study Notes Assistant API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"X-API-Key": api_key},
            timeout=httpx.Timeout(timeout, connect=5.0),
            transport=transport,
        )

    def close(self) -> None:
        """Close pooled connections."""
        self._http.close()

    def _headers(self, end_user_ip: str | None) -> dict[str, str]:
        return {END_USER_IP_HEADER: end_user_ip} if end_user_ip else {}

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiError(504, "The server took too long to respond. Please try again.") from exc
        except httpx.HTTPError as exc:
            raise ApiError(0, "Cannot reach the API server. Is it running?") from exc
        if response.status_code >= 400:
            raise _error_from(response)
        return response

    # ------------------------------------------------------------------ endpoints
    def health(self) -> bool:
        """True if the API answers /health."""
        try:
            return self._http.get("/health", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            return False

    def usage(self) -> dict[str, Any]:
        """GET /usage."""
        return self._request("GET", "/usage").json()

    def documents(self) -> list[dict[str, Any]]:
        """GET /documents."""
        return self._request("GET", "/documents").json()

    def indexing(self) -> dict[str, Any]:
        """GET /indexing: background vector-indexing progress."""
        return self._request("GET", "/indexing").json()

    def ingest(self, filename: str, data: bytes, end_user_ip: str | None = None) -> dict[str, Any]:
        """POST /ingest with one PDF."""
        return self._request(
            "POST",
            "/ingest",
            files={"file": (filename, data, "application/pdf")},
            headers=self._headers(end_user_ip),
        ).json()

    def delete_document(self, doc_id: str, end_user_ip: str | None = None) -> None:
        """DELETE /documents/{doc_id}."""
        self._request("DELETE", f"/documents/{doc_id}", headers=self._headers(end_user_ip))

    def ask_stream(self, question: str, end_user_ip: str | None = None) -> Iterator[dict[str, Any]]:
        """POST /ask (stream) and yield NDJSON events as dicts.

        Raises:
            ApiError: before any event if the request is rejected (401/422/429/...).
        """
        return self._stream("/ask", {"question": question, "stream": True}, end_user_ip)

    def notes_stream(self, doc_id: str, end_user_ip: str | None = None) -> Iterator[dict[str, Any]]:
        """POST /notes and yield NDJSON events (study notes for one document)."""
        return self._stream("/notes", {"doc_id": doc_id}, end_user_ip)

    def _stream(
        self, path: str, body: dict[str, Any], end_user_ip: str | None
    ) -> Iterator[dict[str, Any]]:
        try:
            with self._http.stream(
                "POST", path, json=body, headers=self._headers(end_user_ip)
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise _error_from(response)
                for line in response.iter_lines():
                    if line.strip():
                        yield json.loads(line)
        except httpx.TimeoutException as exc:
            raise ApiError(504, "The answer took too long. Please try again.") from exc
        except httpx.HTTPError as exc:
            raise ApiError(0, "Lost the connection to the API server.") from exc
