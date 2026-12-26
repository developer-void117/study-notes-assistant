"""Embedded-mode backend (Streamlit Community Cloud): same protections as the API."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.container import Container
from tests.fakes import FakeGenAI
from tests.pdf_utils import make_pdf
from tests.test_api import make_client
from ui.api_client import ApiError
from ui.local_backend import LocalBackend


def make_backend(tmp_path: Path, **overrides: object) -> tuple[LocalBackend, Container, FakeGenAI]:
    """Reuse the API test wiring (fake Gemini, fake indexer) without the HTTP layer."""
    _, container, fake = make_client(tmp_path, **overrides)
    return LocalBackend(container.settings, container), container, fake


def token_for(backend: LocalBackend, name: str = "student") -> str:
    """Register a user through the backend and return their session token."""
    return backend.register(name, "correct horse battery staple")["token"]


def test_ask_streams_answer_with_sources(tmp_path: Path) -> None:
    backend, _, _ = make_backend(tmp_path)
    events = list(backend.ask_stream(token_for(backend), "What is a context switch?", "1.2.3.4"))
    types = [e["type"] for e in events]
    assert types[0] == "sources" and "delta" in types and types[-1] == "done"
    assert events[0]["sources"][0]["page"] == 2


def test_ask_rate_limit_returns_429_with_retry_after(tmp_path: Path) -> None:
    backend, _, _ = make_backend(tmp_path, ask_rate_limit="2/minute")
    token = token_for(backend)
    for _ in range(2):
        list(backend.ask_stream(token, "What is a context switch?", "9.9.9.9"))
    with pytest.raises(ApiError) as err:
        list(backend.ask_stream(token, "What is a context switch?", "9.9.9.9"))
    assert err.value.status == 429 and (err.value.retry_after or 0) >= 1
    # a different visitor is not affected
    assert list(backend.ask_stream(token, "What is a context switch?", "8.8.8.8"))


@pytest.mark.parametrize("question", ["", "x" * 1001])
def test_invalid_question_is_422(tmp_path: Path, question: str) -> None:
    backend, _, fake = make_backend(tmp_path)
    with pytest.raises(ApiError) as err:
        list(backend.ask_stream(token_for(backend), question))
    assert err.value.status == 422
    assert fake.calls == 0


def test_ingest_pdf_then_skip_unchanged(tmp_path: Path) -> None:
    backend, _, _ = make_backend(tmp_path)
    token = token_for(backend)
    pdf = make_pdf(["Deadlock needs mutual exclusion and hold and wait."])
    first = backend.ingest(token, "os.pdf", pdf, "1.2.3.4")
    assert first["status"] == "ingested" and first["indexing"] is True
    assert backend.ingest(token, "os.pdf", pdf, "1.2.3.4")["status"] == "skipped"
    assert [d["filename"] for d in backend.documents(token)] == ["os.pdf"]
    assert "stored_name" not in backend.documents(token)[0]
    assert set(backend.indexing(token)) == {"busy", "jobs"}


def test_ingest_rejects_non_pdf_and_oversized(tmp_path: Path) -> None:
    backend, _, _ = make_backend(tmp_path)
    token = token_for(backend)
    with pytest.raises(ApiError) as err:
        backend.ingest(token, "notes.pdf", b"not a pdf at all")
    assert err.value.status == 400
    with pytest.raises(ApiError) as err:
        backend.ingest(token, "big.pdf", b"%PDF" + b"0" * (2 * 1024 * 1024))
    assert err.value.status == 413


def test_usage_and_health(tmp_path: Path) -> None:
    backend, _, _ = make_backend(tmp_path)
    assert backend.health() is True
    usage = backend.usage()
    assert usage["requests_limit"] == 50 and "embed_requests_remaining" in usage
