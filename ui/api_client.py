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
    if body.get("code") in ("account", "session") and detail:
        return ApiError(response.status_code, str(detail), retry)  # already user-facing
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

    def _headers(self, end_user_ip: str | None, token: str | None = None) -> dict[str, str]:
        headers = {END_USER_IP_HEADER: end_user_ip} if end_user_ip else {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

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

    # ------------------------------------------------------------------ meta
    def health(self) -> bool:
        """True if the API answers /health."""
        try:
            return self._http.get("/health", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            return False

    def usage(self) -> dict[str, Any]:
        """GET /usage (app-wide AI quota)."""
        return self._request("GET", "/usage").json()

    # ------------------------------------------------------------------ accounts
    def register(
        self,
        username: str,
        password: str,
        display_name: str | None = None,
        end_user_ip: str | None = None,
        guest_token: str | None = None,
    ) -> dict[str, Any]:
        """POST /auth/register -> {"token", "user"} (a guest token moves the guest's PDF)."""
        body = {"username": username, "password": password, "display_name": display_name}
        headers = self._headers(end_user_ip, guest_token)
        return self._request("POST", "/auth/register", json=body, headers=headers).json()

    def login(
        self,
        username: str,
        password: str,
        end_user_ip: str | None = None,
        guest_token: str | None = None,
    ) -> dict[str, Any]:
        """POST /auth/login -> {"token", "user"} (a guest token moves the guest's PDF)."""
        body = {"username": username, "password": password}
        headers = self._headers(end_user_ip, guest_token)
        return self._request("POST", "/auth/login", json=body, headers=headers).json()

    def quiz(
        self, token: str, doc_id: str, topic: str | None = None, end_user_ip: str | None = None
    ) -> dict[str, Any]:
        """POST /quiz -> {"questions": [...]} (answers are not included)."""
        body: dict[str, Any] = {"doc_id": doc_id}
        if topic:
            body["topic"] = topic
        headers = self._headers(end_user_ip, token)
        return self._request("POST", "/quiz", json=body, headers=headers).json()

    def answer(self, token: str, question_id: str, chosen: int) -> dict[str, Any]:
        """POST /quiz/answer -> {"correct", "answer_index", "explanation", ...}."""
        body = {"question_id": question_id, "chosen": int(chosen)}
        return self._request(
            "POST", "/quiz/answer", json=body, headers=self._headers(None, token)
        ).json()

    def progress(self, token: str) -> dict[str, Any]:
        """GET /progress."""
        return self._request("GET", "/progress", headers=self._headers(None, token)).json()

    def revision(self, token: str) -> dict[str, Any]:
        """GET /revision."""
        return self._request("GET", "/revision", headers=self._headers(None, token)).json()

    def focus_state(self, token: str) -> dict[str, Any]:
        """GET /focus."""
        return self._request("GET", "/focus", headers=self._headers(None, token)).json()

    def focus_start(self, token: str, minutes: int) -> dict[str, Any]:
        """POST /focus/start."""
        return self._request(
            "POST",
            "/focus/start",
            json={"minutes": int(minutes)},
            headers=self._headers(None, token),
        ).json()

    def focus_stop(self, token: str) -> dict[str, Any]:
        """POST /focus/stop -> {"minutes", "completed", "planned_minutes"}."""
        return self._request("POST", "/focus/stop", headers=self._headers(None, token)).json()

    def calendar(self, token: str, month: str | None = None) -> dict[str, Any]:
        """GET /calendar?month=YYYY-MM."""
        params = {"month": month} if month else None
        return self._request(
            "GET", "/calendar", params=params, headers=self._headers(None, token)
        ).json()

    def calendar_day(self, token: str, day: str) -> dict[str, Any]:
        """GET /calendar/day?day=YYYY-MM-DD."""
        return self._request(
            "GET", "/calendar/day", params={"day": day}, headers=self._headers(None, token)
        ).json()

    def update_study(self, token: str, **fields: Any) -> dict[str, Any]:
        """PATCH /me/study."""
        body = {k: v for k, v in fields.items() if k in ("exam", "level", "exam_date")}
        return self._request(
            "PATCH", "/me/study", json=body, headers=self._headers(None, token)
        ).json()

    def login_google(
        self, id_token: str, end_user_ip: str | None = None, guest_token: str | None = None
    ) -> dict[str, Any]:
        """POST /auth/google -> {"token", "user", "created"}."""
        headers = self._headers(end_user_ip, guest_token)
        body = {"id_token": id_token}
        return self._request("POST", "/auth/google", json=body, headers=headers).json()

    def start_guest(self, end_user_ip: str | None = None) -> dict[str, Any]:
        """POST /auth/guest -> {"token", "user"}."""
        return self._request("POST", "/auth/guest", headers=self._headers(end_user_ip)).json()

    def logout(self, token: str) -> None:
        """POST /auth/logout (ends this session)."""
        self._request("POST", "/auth/logout", headers=self._headers(None, token))

    def me(self, token: str, end_user_ip: str | None = None) -> dict[str, Any]:
        """GET /me -> {"user", "stats", "guest_prompts_left"}."""
        return self._request("GET", "/me", headers=self._headers(end_user_ip, token)).json()

    def update_profile(self, token: str, **fields: Any) -> dict[str, Any]:
        """PATCH /me (display_name, timezone, daily_goal) -> the updated user."""
        return self._request("PATCH", "/me", json=fields, headers=self._headers(None, token)).json()

    def change_password(self, token: str, current_password: str, new_password: str) -> None:
        """POST /me/password (signs out every other session)."""
        body = {"current_password": current_password, "new_password": new_password}
        self._request("POST", "/me/password", json=body, headers=self._headers(None, token))

    def delete_account(self, token: str, password: str | None) -> None:
        """POST /me/delete: the account, its library links and its streak are deleted."""
        body = {"password": password}
        self._request("POST", "/me/delete", json=body, headers=self._headers(None, token))

    # ------------------------------------------------------------------ library
    def documents(self, token: str) -> list[dict[str, Any]]:
        """GET /documents (this user's library)."""
        return self._request("GET", "/documents", headers=self._headers(None, token)).json()

    def indexing(self, token: str) -> dict[str, Any]:
        """GET /indexing: background vector-indexing progress for this user's PDFs."""
        return self._request("GET", "/indexing", headers=self._headers(None, token)).json()

    def ingest(
        self, token: str, filename: str, data: bytes, end_user_ip: str | None = None
    ) -> dict[str, Any]:
        """POST /ingest with one PDF."""
        return self._request(
            "POST",
            "/ingest",
            files={"file": (filename, data, "application/pdf")},
            headers=self._headers(end_user_ip, token),
        ).json()

    def delete_document(self, token: str, doc_id: str, end_user_ip: str | None = None) -> None:
        """DELETE /documents/{doc_id} (from this user's library)."""
        self._request("DELETE", f"/documents/{doc_id}", headers=self._headers(end_user_ip, token))

    def ask_stream(
        self,
        token: str,
        question: str,
        end_user_ip: str | None = None,
        focus: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """POST /ask (stream) and yield NDJSON events as dicts.

        Raises:
            ApiError: before any event if the request is rejected (401/403/422/429/...).
        """
        body: dict[str, Any] = {"question": question, "stream": True}
        if focus:
            body["focus"] = focus
        if history:
            body["history"] = history
        return self._stream("/ask", body, end_user_ip, token)

    def notes_stream(
        self, token: str, doc_id: str, end_user_ip: str | None = None
    ) -> Iterator[dict[str, Any]]:
        """POST /notes and yield NDJSON events (study notes for one document)."""
        return self._stream("/notes", {"doc_id": doc_id}, end_user_ip, token)

    def _stream(
        self, path: str, body: dict[str, Any], end_user_ip: str | None, token: str
    ) -> Iterator[dict[str, Any]]:
        try:
            with self._http.stream(
                "POST", path, json=body, headers=self._headers(end_user_ip, token)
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
