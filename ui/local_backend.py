"""In-process backend for one-process hosting (Streamlit Community Cloud).

Same methods and errors as :class:`ui.api_client.ApiClient`, so the UI does not care
which one it talks to. The protections that the FastAPI layer provides in API mode are
applied here instead:

- accounts: every data call needs a session token (``ApiError(401)`` if it is missing or
  expired), and works only on that user's library;
- per-user rate limits (same ``ASK_RATE_LIMIT`` / ``INGEST_RATE_LIMIT`` strings, moving
  window, keyed by the visitor's IP or, failing that, their browser session);
- upload size limit and question validation (the same pydantic schema as the API);
- generic, friendly error messages (details only in server logs).
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from typing import Any

from limits import parse_many
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter
from pydantic import ValidationError

from app.accounts import AccountError, Principal
from app.api.schemas import DOC_ID_PATTERN, AskRequest
from app.config import Settings
from app.container import Container
from app.ingestion.loader import IngestionError
from app.logging_config import get_logger
from ui.api_client import ApiError

log = get_logger(__name__)


class LocalBackend:
    """Runs ingestion and RAG in this process, behind the same interface as the API client."""

    def __init__(self, settings: Settings, container: Container | None = None) -> None:
        self.settings = settings
        self.container = container or Container(settings)
        self._limiter = MovingWindowRateLimiter(MemoryStorage())
        self._ask_limits = parse_many(settings.ask_rate_limit)
        self._ingest_limits = parse_many(settings.ingest_rate_limit)
        self._auth_limits = parse_many(settings.auth_rate_limit)
        try:  # re-queue chunks that never got vectors (restart, model change)
            self.container.indexer.resume_missing()
        except Exception as exc:  # the app must still start (e.g. no key yet)
            log.warning("index_resume_failed", error=type(exc).__name__)

    # ------------------------------------------------------------------ helpers
    def _check_rate(self, name: str, limits: list[Any], who: str | None) -> None:
        key = who or "anonymous"
        for item in limits:
            if not self._limiter.hit(item, name, key):
                reset = self._limiter.get_window_stats(item, name, key).reset_time
                retry = max(1, int(reset - time.time()) + 1)
                log.info("rate_limited", endpoint=name, limit=str(item))
                raise ApiError(429, f"You're going a bit fast. Please wait {retry} seconds.", retry)

    def _principal(self, token: str | None) -> Principal:
        principal = self.container.accounts.authenticate(token)
        if principal is None:
            raise ApiError(401, "Your session has ended. Please sign in again.")
        return principal

    @staticmethod
    def _account_error(exc: AccountError) -> ApiError:
        return ApiError(exc.status, exc.message, exc.retry_after)

    def _session(self, principal: Principal, token: str) -> dict[str, Any]:
        return {"token": token, "user": principal.public()}

    # ------------------------------------------------------------------ meta
    def health(self) -> bool:
        """Always up: there is no separate server."""
        return True

    def usage(self) -> dict[str, Any]:
        """Today's app-wide AI usage."""
        return self.container.usage_payload()

    # ------------------------------------------------------------------ accounts
    def register(
        self,
        username: str,
        password: str,
        display_name: str | None = None,
        end_user_ip: str | None = None,
        guest_token: str | None = None,
    ) -> dict[str, Any]:
        """Create an account and sign in (a guest's PDF moves into the new account)."""
        self._check_rate("auth", self._auth_limits, end_user_ip)
        try:
            principal, token = self.container.accounts.register(
                username, password, display_name, end_user_ip
            )
        except AccountError as exc:
            raise self._account_error(exc) from exc
        self.container.accounts.adopt_guest(principal, guest_token)
        return self._session(principal, token)

    def login(
        self,
        username: str,
        password: str,
        end_user_ip: str | None = None,
        guest_token: str | None = None,
    ) -> dict[str, Any]:
        """Sign in with a username and password (a guest's PDF moves into the account)."""
        self._check_rate("auth", self._auth_limits, end_user_ip)
        try:
            principal, token = self.container.accounts.login(username, password, end_user_ip)
        except AccountError as exc:
            raise self._account_error(exc) from exc
        self.container.accounts.adopt_guest(principal, guest_token)
        return self._session(principal, token)

    def login_google(
        self, id_token: str, end_user_ip: str | None = None, guest_token: str | None = None
    ) -> dict[str, Any]:
        """Sign in or up with a Google ID token (verified against Google's keys)."""
        self._check_rate("auth", self._auth_limits, end_user_ip)
        try:
            principal, token, created = self.container.login_google(
                id_token, end_user_ip, guest_token
            )
        except AccountError as exc:
            raise self._account_error(exc) from exc
        return {**self._session(principal, token), "created": created}

    def start_guest(self, end_user_ip: str | None = None) -> dict[str, Any]:
        """Start a guest session (limited prompts, deleted after a day)."""
        self._check_rate("auth", self._auth_limits, end_user_ip)
        self.container.purge_expired()
        try:
            principal, token = self.container.accounts.start_guest(end_user_ip)
        except AccountError as exc:
            raise self._account_error(exc) from exc
        return self._session(principal, token)

    def logout(self, token: str) -> None:
        """End this session (guests: their data is deleted at once)."""
        principal = self.container.accounts.authenticate(token)
        if principal is not None and principal.is_guest:
            self.container.user_delete_account(principal, None)
        self.container.accounts.logout(token)

    def me(self, token: str, end_user_ip: str | None = None) -> dict[str, Any]:
        """Profile, streak stats and (for guests) prompts left."""
        principal = self._principal(token)
        accounts = self.container.accounts
        return {
            "user": principal.public(),
            "stats": None if principal.is_guest else accounts.stats(principal),
            "study": self.container.study.profile(principal),
            "guest_prompts_left": accounts.guest_prompts_left(principal, end_user_ip),
            "guest_prompt_limit": self.settings.guest_prompt_limit,
        }

    def update_profile(self, token: str, **fields: Any) -> dict[str, Any]:
        """Change display name, timezone or daily goal."""
        principal = self._principal(token)
        allowed = {
            k: v for k, v in fields.items() if k in ("display_name", "timezone", "daily_goal")
        }
        try:
            return self.container.accounts.update_profile(principal, **allowed).public()
        except AccountError as exc:
            raise self._account_error(exc) from exc

    def change_password(self, token: str, current_password: str, new_password: str) -> None:
        """Change the password; every other session is signed out."""
        principal = self._principal(token)
        try:
            self.container.accounts.change_password(
                principal, current_password, new_password, keep_token=token
            )
        except AccountError as exc:
            raise self._account_error(exc) from exc

    def delete_account(self, token: str, password: str | None) -> None:
        """Delete the account and everything only it had."""
        principal = self._principal(token)
        try:
            self.container.user_delete_account(principal, password)
        except AccountError as exc:
            raise self._account_error(exc) from exc

    # ------------------------------------------------------------------ library
    def documents(self, token: str) -> list[dict[str, Any]]:
        """This user's documents, newest first."""
        return self.container.accounts.documents(self._principal(token))

    def indexing(self, token: str) -> dict[str, Any]:
        """Background vector-indexing progress for this user's documents."""
        return self.container.user_indexing(self._principal(token))

    def ingest(
        self, token: str, filename: str, data: bytes, end_user_ip: str | None = None
    ) -> dict[str, Any]:
        """Add one PDF (keyword-searchable at once; vectors are built in the background)."""
        principal = self._principal(token)
        self._check_rate("ingest", self._ingest_limits, end_user_ip)
        if len(data) > self.settings.max_upload_bytes:
            raise ApiError(413, f"File is larger than {self.settings.max_upload_mb} MB.")
        try:
            result = self.container.user_ingest(principal, data, filename)
        except AccountError as exc:
            raise self._account_error(exc) from exc
        except IngestionError as exc:
            log.info("ingest_rejected", reason=type(exc).__name__)
            raise ApiError(exc.status_code, str(exc)) from exc
        except Exception as exc:
            log.exception("ingest_failed")
            raise ApiError(500, "The server had a problem. Please try again.") from exc
        return dict(result.__dict__)

    def delete_document(self, token: str, doc_id: str, end_user_ip: str | None = None) -> None:
        """Remove a document from this user's library (same limits as uploads)."""
        principal = self._principal(token)
        self._check_rate("ingest", self._ingest_limits, end_user_ip)
        if not re.fullmatch(DOC_ID_PATTERN, doc_id) or not self.container.user_delete(
            principal, doc_id
        ):
            raise ApiError(404, "That document is no longer in your library.")

    def notes_stream(
        self, token: str, doc_id: str, end_user_ip: str | None = None
    ) -> Iterator[dict[str, Any]]:
        """Study notes for one document, as events (same limits as questions)."""
        principal = self._principal(token)
        self._check_rate("ask", self._ask_limits, end_user_ip)
        try:
            self.container.accounts.consume_guest_prompt(principal, end_user_ip)
        except AccountError as exc:
            raise self._account_error(exc) from exc
        try:
            yield from self.container.user_notes(principal, doc_id)
        except Exception:
            log.exception("notes_stream_failed")
            yield {"type": "error", "code": "internal", "message": "Something went wrong."}

    def quiz(
        self, token: str, doc_id: str, topic: str | None = None, end_user_ip: str | None = None
    ) -> dict[str, Any]:
        """A new quiz (same limits as questions; counts as a guest prompt)."""
        principal = self._principal(token)
        self._check_rate("ask", self._ask_limits, end_user_ip)
        try:
            self.container.accounts.consume_guest_prompt(principal, end_user_ip)
            return self.container.user_quiz(principal, doc_id, topic)
        except AccountError as exc:
            raise self._account_error(exc) from exc

    def answer(self, token: str, question_id: str, chosen: int) -> dict[str, Any]:
        """Check one answer and schedule its next review."""
        principal = self._principal(token)
        try:
            return self.container.study.answer(principal, question_id, int(chosen))
        except AccountError as exc:
            raise self._account_error(exc) from exc

    def progress(self, token: str) -> dict[str, Any]:
        """Accuracy per topic, weakest first."""
        return self.container.study.progress(self._principal(token))

    def revision(self, token: str) -> dict[str, Any]:
        """Today's due questions (up to 10)."""
        return self.container.study.revision(self._principal(token))

    def focus_state(self, token: str) -> dict[str, Any]:
        """The running focus session and today's focus minutes."""
        return self.container.focus.state(self._principal(token))

    def focus_start(self, token: str, minutes: int) -> dict[str, Any]:
        """Start a focus session (the server keeps the time)."""
        try:
            return self.container.focus.start(self._principal(token), int(minutes))
        except AccountError as exc:
            raise self._account_error(exc) from exc

    def focus_stop(self, token: str) -> dict[str, Any]:
        """Stop the running session; returns the minutes credited."""
        try:
            return self.container.focus.stop(self._principal(token))
        except AccountError as exc:
            raise self._account_error(exc) from exc

    def calendar(self, token: str, month: str | None = None) -> dict[str, Any]:
        """One month of focus minutes and study actions."""
        try:
            return self.container.focus.calendar(self._principal(token), month)
        except AccountError as exc:
            raise self._account_error(exc) from exc

    def calendar_day(self, token: str, day: str) -> dict[str, Any]:
        """One day in detail: focus sessions and study actions."""
        try:
            return self.container.focus.day_detail(self._principal(token), day)
        except AccountError as exc:
            raise self._account_error(exc) from exc

    def update_study(self, token: str, **fields: Any) -> dict[str, Any]:
        """Change exam, level or exam date."""
        principal = self._principal(token)
        allowed = {k: v for k, v in fields.items() if k in ("exam", "level", "exam_date")}
        try:
            return self.container.study.update_profile(principal, **allowed)
        except AccountError as exc:
            raise self._account_error(exc) from exc

    def ask_stream(
        self,
        token: str,
        question: str,
        end_user_ip: str | None = None,
        focus: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Answer events, exactly like the API's NDJSON stream."""
        principal = self._principal(token)
        self._check_rate("ask", self._ask_limits, end_user_ip)
        try:
            request = AskRequest(question=question, focus=focus or [], history=history or [])
            clean = request.question
        except ValidationError as exc:
            message = exc.errors()[0].get("msg", "That request was not valid.")
            raise ApiError(422, str(message).removeprefix("Value error, ")) from exc
        try:
            self.container.accounts.consume_guest_prompt(principal, end_user_ip)
        except AccountError as exc:
            raise self._account_error(exc) from exc
        try:
            turns = [(t.role, t.text) for t in request.history]
            yield from self.container.user_ask(principal, clean, request.focus, turns)
        except Exception:
            log.exception("stream_failed")
            yield {"type": "error", "code": "internal", "message": "Something went wrong."}
