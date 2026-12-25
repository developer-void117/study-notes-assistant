"""In-process backend for one-process hosting (Streamlit Community Cloud).

Same methods and errors as :class:`ui.api_client.ApiClient`, so the UI does not care
which one it talks to. The protections that the FastAPI layer provides in API mode are
applied here instead:

- per-user rate limits (same ``ASK_RATE_LIMIT`` / ``INGEST_RATE_LIMIT`` strings, moving
  window, keyed by the visitor's IP or, failing that, their browser session);
- upload size limit and question validation (the same pydantic schema as the API);
- generic, friendly error messages (details only in server logs).
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import asdict
from typing import Any

from limits import parse_many
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter
from pydantic import ValidationError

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

    # ------------------------------------------------------------------ "endpoints"
    def health(self) -> bool:
        """Always up: there is no separate server."""
        return True

    def usage(self) -> dict[str, Any]:
        """Today's usage."""
        return self.container.usage_payload()

    def documents(self) -> list[dict[str, Any]]:
        """Ingested documents, newest first."""
        return [
            {k: v for k, v in asdict(d).items() if k != "stored_name"}
            for d in self.container.registry.list_documents()
        ]

    def indexing(self) -> dict[str, Any]:
        """Background vector-indexing progress."""
        indexer = self.container.indexer
        return {"busy": indexer.busy(), "jobs": indexer.status()}

    def ingest(self, filename: str, data: bytes, end_user_ip: str | None = None) -> dict[str, Any]:
        """Add one PDF (keyword-searchable at once; vectors are built in the background)."""
        self._check_rate("ingest", self._ingest_limits, end_user_ip)
        if len(data) > self.settings.max_upload_bytes:
            raise ApiError(413, f"File is larger than {self.settings.max_upload_mb} MB.")
        try:
            result = self.container.background_pipeline.ingest_bytes(data, filename)
        except IngestionError as exc:
            log.info("ingest_rejected", reason=type(exc).__name__)
            raise ApiError(exc.status_code, str(exc)) from exc
        except Exception as exc:
            log.exception("ingest_failed")
            raise ApiError(500, "The server had a problem. Please try again.") from exc
        return dict(result.__dict__)

    def delete_document(self, doc_id: str, end_user_ip: str | None = None) -> None:
        """Delete a document everywhere (same limits as uploads)."""
        self._check_rate("ingest", self._ingest_limits, end_user_ip)
        if not re.fullmatch(DOC_ID_PATTERN, doc_id) or not self.container.delete_document(doc_id):
            raise ApiError(404, "That document is no longer in your library.")

    def notes_stream(self, doc_id: str, end_user_ip: str | None = None) -> Iterator[dict[str, Any]]:
        """Study notes for one document, as events (same limits as questions)."""
        self._check_rate("ask", self._ask_limits, end_user_ip)
        try:
            yield from self.container.rag.stream_notes(doc_id)
        except Exception:
            log.exception("notes_stream_failed")
            yield {"type": "error", "code": "internal", "message": "Something went wrong."}

    def ask_stream(self, question: str, end_user_ip: str | None = None) -> Iterator[dict[str, Any]]:
        """Answer events, exactly like the API's NDJSON stream."""
        self._check_rate("ask", self._ask_limits, end_user_ip)
        try:
            clean = AskRequest(question=question).question
        except ValidationError as exc:
            message = exc.errors()[0].get("msg", "That request was not valid.")
            raise ApiError(422, str(message).removeprefix("Value error, ")) from exc
        try:
            yield from self.container.rag.stream_answer(clean)
        except Exception:
            log.exception("stream_failed")
            yield {"type": "error", "code": "internal", "message": "Something went wrong."}
