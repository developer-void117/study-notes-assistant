"""API + security tests. Gemini is faked; retrieval is faked except where noted."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings
from app.container import Container
from app.ingestion.indexing import BackgroundIndexer
from app.ingestion.pipeline import IngestionPipeline
from app.llm.base import LLMNotConfiguredError, LLMQuotaExhaustedError
from app.llm.gemini import GeminiClient
from app.llm.limiter import QuotaGuard, RateLimiter
from app.rag.service import RAGService
from tests.fakes import FakeGenAI, FakeRetriever, FakeVectorIndex, ranked
from tests.pdf_utils import make_pdf

API_KEY = "test-app-key-0123456789abcdef"
HEADERS = {"X-API-Key": API_KEY}
TEST_PASSWORD = "correct horse battery staple"  # fake, for tests only
CHUNKS = [ranked("A context switch saves process state in the PCB.", page=2)]


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "app_api_key": API_KEY,
        "gemini_api_key": "fake-gemini-key",
        "ask_rate_limit": "100/minute",
        "ingest_rate_limit": "100/minute",
        "max_upload_mb": 1,
        "max_pdf_pages": 5,
        "gemini_rpd": 50,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def make_client(
    tmp_path: Path,
    fake: FakeGenAI | None = None,
    chunks: list | None = None,
    indexer_target: FakeVectorIndex | None = None,
    **overrides: object,
) -> tuple[TestClient, Container, FakeGenAI]:
    settings = make_settings(tmp_path, **overrides)
    container = Container(settings)
    fake = fake or FakeGenAI(["A context switch saves state [1]."])
    words: Callable[[str], int] = lambda text: len(text.split())  # noqa: E731
    container.__dict__["pipeline"] = IngestionPipeline(
        settings, container.registry, indexers=[], token_counter=words
    )
    # Background indexing with a fake vector index: no thread ever reaches Gemini.
    container.__dict__["indexer"] = BackgroundIndexer(
        indexer_target or FakeVectorIndex(), container.registry, container.embed_counter
    )
    container.__dict__["background_pipeline"] = IngestionPipeline(
        settings, container.registry, token_counter=words, background=container.indexer
    )
    guard = QuotaGuard(RateLimiter(1000, 10**7), container.usage_counter, max_wait=0)
    container.__dict__["rag"] = RAGService(
        settings,
        FakeRetriever(CHUNKS if chunks is None else chunks),
        container.answer_cache,
        container.usage_counter,
        lambda: GeminiClient(settings, guard, sdk_client=fake),
        registry=container.registry,
    )
    client = TestClient(create_app(settings, container))
    # Data endpoints need a signed-in user: every request from this client carries one.
    _, token = container.accounts.register("tester", TEST_PASSWORD)
    client.headers["Authorization"] = f"Bearer {token}"
    return client, container, fake


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path)[0]


def ndjson(response) -> list[dict]:  # type: ignore[no-untyped-def]
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


# --------------------------------------------------------------------------- health
def test_health_needs_no_auth_and_is_not_rate_limited(tmp_path: Path) -> None:
    client, *_ = make_client(tmp_path, ask_rate_limit="1/minute")
    for _ in range(30):
        response = client.get("/health")
        assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "1.0.0"}


def test_security_headers_present(client: TestClient) -> None:
    response = client.get("/health")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Cache-Control"] == "no-store"
    assert "default-src 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Request-ID"]


def test_docs_disabled_by_default(client: TestClient) -> None:
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


# --------------------------------------------------------------------------- auth (401)
@pytest.mark.parametrize(
    ("method", "path"),
    [("post", "/ask"), ("post", "/ingest"), ("get", "/usage"), ("get", "/documents")],
)
@pytest.mark.parametrize(
    "headers", [{}, {"X-API-Key": "wrong-key-wrong-key-wrong"}, {"X-API-Key": ""}]
)
def test_protected_endpoints_require_valid_api_key(
    client: TestClient, method: str, path: str, headers: dict[str, str]
) -> None:
    response = getattr(client, method)(path, headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid or missing API key."}


@pytest.mark.parametrize("bad_key", [None, "short", "long-random-string"])
def test_missing_or_weak_server_key_fails_closed(tmp_path: Path, bad_key: str | None) -> None:
    client, *_ = make_client(tmp_path, app_api_key=bad_key)
    response = client.get("/usage", headers={"X-API-Key": bad_key or "x"})
    assert response.status_code == 503


# --------------------------------------------------------------------------- ask
def test_ask_streams_ndjson_events(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "What is a context switch?"}, headers=HEADERS)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = ndjson(response)
    assert events[0]["type"] == "sources"
    assert events[-1]["type"] == "done" and events[-1]["status"] == "answered"
    answer = "".join(e["text"] for e in events if e["type"] == "delta")
    assert "[1]" in answer


def test_ask_non_streaming_json(client: TestClient) -> None:
    response = client.post(
        "/ask", json={"question": "context switch?", "stream": False}, headers=HEADERS
    )
    body = response.json()
    assert response.status_code == 200 and body["status"] == "answered"
    assert body["sources"][0]["file"] == "notes.pdf" and body["sources"][0]["page"] == 2


def test_ask_not_found_does_not_call_gemini(tmp_path: Path) -> None:
    client, _, fake = make_client(tmp_path, chunks=[ranked("x", score=0.1)])
    body = client.post(
        "/ask", json={"question": "Capital of France?", "stream": False}, headers=HEADERS
    ).json()
    assert body["answer"] == "Not found in your notes." and fake.calls == 0


def test_daily_limit_returns_429_with_ist_reset_without_calling_gemini(tmp_path: Path) -> None:
    client, container, fake = make_client(tmp_path, gemini_rpd=1)
    container.usage_counter.try_consume()
    response = client.post("/ask", json={"question": "q", "stream": False}, headers=HEADERS)
    assert response.status_code == 429
    assert response.json()["answer"].startswith("Daily limit reached, resets at")
    assert "IST" in response.json()["answer"]
    assert int(response.headers["Retry-After"]) > 0
    assert fake.calls == 0


# --------------------------------------------------------------------------- validation (422)
@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   \n\t  "},
        {"question": "\x00\x01\x07"},  # only control characters -> empty after cleaning
        {"question": "a" * 1001},
        {"question": "a" * 20_000},
        {"question": 42},
        {},
        {"question": "ok", "unexpected": True},
    ],
)
def test_invalid_questions_rejected_with_422(client: TestClient, payload: dict) -> None:
    response = client.post("/ask", json=payload, headers=HEADERS)
    assert response.status_code == 422
    assert "a" * 100 not in response.text  # input is never echoed back


def test_control_characters_are_stripped_not_rejected(tmp_path: Path) -> None:
    client, _, fake = make_client(tmp_path)
    response = client.post(
        "/ask", json={"question": "What is\x00 a\u200b PCB?\x07", "stream": False}, headers=HEADERS
    )
    assert response.status_code == 200
    assert "<question>\nWhat is a PCB?\n</question>" in (fake.last_prompt or "")


# --------------------------------------------------------------------------- ingest (400/413)
def test_ingest_pdf_then_skip_duplicate(client: TestClient) -> None:
    pdf = make_pdf(["Semaphores use wait and signal operations for synchronization."])
    first = client.post(
        "/ingest", files={"file": ("os.pdf", pdf, "application/pdf")}, headers=HEADERS
    )
    assert first.status_code == 200 and first.json()["status"] == "ingested"
    second = client.post(
        "/ingest", files={"file": ("copy.pdf", pdf, "application/pdf")}, headers=HEADERS
    )
    assert second.json()["status"] == "skipped"
    docs = client.get("/documents", headers=HEADERS).json()
    assert [d["filename"] for d in docs] == ["os.pdf"]


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("notes.txt", b"%PDF-1.7 fake", "Only .pdf"),
        ("notes.pdf", b"MZ\x90 not a pdf", "not a valid PDF"),
        ("notes.pdf", b"<html>hi</html>", "not a valid PDF"),
    ],
)
def test_non_pdf_uploads_rejected_with_400(
    client: TestClient, filename: str, content: bytes, message: str
) -> None:
    response = client.post(
        "/ingest", files={"file": (filename, content, "application/pdf")}, headers=HEADERS
    )
    assert response.status_code == 400
    assert message in response.json()["detail"]


def test_encrypted_and_too_many_pages_rejected(client: TestClient) -> None:
    from tests.pdf_utils import make_encrypted_pdf

    enc = client.post("/ingest", files={"file": ("e.pdf", make_encrypted_pdf())}, headers=HEADERS)
    assert enc.status_code == 400 and "Encrypted" in enc.json()["detail"]
    long_pdf = make_pdf([f"page {i} text here" for i in range(6)])  # limit is 5 in tests
    pages = client.post("/ingest", files={"file": ("long.pdf", long_pdf)}, headers=HEADERS)
    assert pages.status_code == 400 and "limit is 5" in pages.json()["detail"]


def test_oversized_upload_rejected_with_413(client: TestClient) -> None:
    big = b"%PDF-1.7\n" + b"0" * (1024 * 1024 + 10)  # just over MAX_UPLOAD_MB=1
    response = client.post(
        "/ingest", files={"file": ("big.pdf", big, "application/pdf")}, headers=HEADERS
    )
    assert response.status_code == 413


def test_oversized_json_body_rejected_with_413(client: TestClient) -> None:
    response = client.post(
        "/ask",
        content=b'{"question": "' + b"a" * 100_000 + b'"}',
        headers={**HEADERS, "Content-Type": "application/json"},
    )
    assert response.status_code == 413


# --------------------------------------------------------------------------- rate limits (429)
def test_ask_rate_limit_returns_429_with_retry_after(tmp_path: Path) -> None:
    client, *_ = make_client(tmp_path, ask_rate_limit="2/minute;200/day")
    codes = [
        client.post("/ask", json={"question": "q", "stream": False}, headers=HEADERS).status_code
        for _ in range(3)
    ]
    assert codes == [200, 200, 429]
    response = client.post("/ask", json={"question": "q"}, headers=HEADERS)
    assert response.status_code == 429
    assert 1 <= int(response.headers["Retry-After"]) <= 60
    assert "retry in" in response.json()["detail"].lower()


def test_ingest_rate_limit(tmp_path: Path) -> None:
    client, *_ = make_client(tmp_path, ingest_rate_limit="1/minute")
    pdf = make_pdf(["Deadlock requires circular wait among processes."])
    assert (
        client.post("/ingest", files={"file": ("a.pdf", pdf)}, headers=HEADERS).status_code == 200
    )
    assert (
        client.post("/ingest", files={"file": ("a.pdf", pdf)}, headers=HEADERS).status_code == 429
    )


def test_end_user_ip_header_separates_ui_users_but_needs_api_key(tmp_path: Path) -> None:
    client, *_ = make_client(tmp_path, ask_rate_limit="1/minute")
    body = {"question": "q", "stream": False}
    user_a = {**HEADERS, "X-End-User-IP": "203.0.113.1"}
    user_b = {**HEADERS, "X-End-User-IP": "203.0.113.2"}
    assert client.post("/ask", json=body, headers=user_a).status_code == 200
    assert client.post("/ask", json=body, headers=user_a).status_code == 429
    assert client.post("/ask", json=body, headers=user_b).status_code == 200  # separate bucket


def test_usage_reports_counts_and_reset_time(tmp_path: Path) -> None:
    client, *_ = make_client(tmp_path)
    for _ in range(2):  # second is a cache hit
        client.post("/ask", json={"question": "context switch?", "stream": False}, headers=HEADERS)
    usage = client.get("/usage", headers=HEADERS).json()
    assert usage["requests_used"] == 1 and usage["cache_hits"] == 1
    assert usage["requests_remaining"] == usage["requests_limit"] - 1
    assert "IST" in usage["reset_at_display"]
    assert usage["model"] == "gemini-3.5-flash-lite"
    assert usage["embedding_model"] == "gemini-embedding-001"
    assert usage["embed_requests_used"] == 0
    assert usage["embed_requests_remaining"] == usage["embed_requests_limit"]


@pytest.mark.parametrize(
    ("error", "state", "text"),
    [
        (
            LLMQuotaExhaustedError("Daily limit reached (embeddings)"),
            "paused",
            "Daily limit for processing new notes reached",
        ),
        (LLMNotConfiguredError("GEMINI_API_KEY is not set"), "failed", "not configured"),
    ],
)
def test_upload_is_instant_and_embedding_errors_show_in_progress(
    tmp_path: Path, error: Exception, state: str, text: str
) -> None:
    target = FakeVectorIndex(fail_with=error)
    client, container, _ = make_client(tmp_path, indexer_target=target)
    pdf = make_pdf(["Paging divides memory into frames of equal size for processes."])
    response = client.post(
        "/ingest", files={"file": ("notes.pdf", pdf, "application/pdf")}, headers=HEADERS
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ingested" and response.json()["indexing"] is True
    assert len(container.registry.list_documents()) == 1  # keyword-searchable right away
    assert container.indexer.wait_idle(5)
    job = client.get("/indexing", headers=HEADERS).json()["jobs"][0]
    assert job["state"] == state and text in job["message"]
    assert "GEMINI_API_KEY" not in json.dumps(job)  # no internals leaked


def test_indexing_progress_requires_auth_and_reports_done(tmp_path: Path) -> None:
    client, container, _ = make_client(tmp_path)
    assert client.get("/indexing").status_code == 401
    pdf = make_pdf(["Semaphores and monitors synchronise concurrent processes safely."])
    client.post("/ingest", files={"file": ("n.pdf", pdf, "application/pdf")}, headers=HEADERS)
    assert container.indexer.wait_idle(5)
    body = client.get("/indexing", headers=HEADERS).json()
    assert body["busy"] is False and body["jobs"][0]["state"] == "done"
    assert body["jobs"][0]["percent"] == 100


def test_cors_allows_only_streamlit_origin(client: TestClient) -> None:
    ok = client.options(
        "/ask",
        headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "POST"},
    )
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8501"
    evil = client.options(
        "/ask", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"}
    )
    assert "access-control-allow-origin" not in evil.headers


def test_unexpected_errors_are_generic(tmp_path: Path) -> None:
    client, container, _ = make_client(tmp_path)

    def boom() -> None:
        raise RuntimeError("secret internal detail /home/app/data")

    container.usage_counter.snapshot = boom  # type: ignore[method-assign]
    response = TestClient(client.app, raise_server_exceptions=False).get("/usage", headers=HEADERS)
    assert response.status_code == 500
    assert "secret" not in response.text and response.json() == {"detail": "Internal server error."}
