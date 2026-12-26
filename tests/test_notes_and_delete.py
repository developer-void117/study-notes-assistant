"""Study notes for whole documents, "make notes" intent matching, and deleting documents."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion.indexing import BackgroundIndexer
from app.llm.limiter import DailyRequestCounter
from app.rag.prompt import NOTES_SYSTEM_PROMPT, build_notes_prompt
from app.rag.service import NOTES_MIN_OUTPUT_TOKENS, notes_output_tokens
from tests.fakes import FakeEmbedder, FakeGenAI, FakeResponse, _Usage
from tests.pdf_utils import make_pdf
from tests.test_api import HEADERS, make_client
from ui.api_client import ApiError
from ui.intents import is_notes_request, match_documents, resolve_notes
from ui.local_backend import LocalBackend

PAGES = [
    "A semaphore is an integer accessed only through atomic wait and signal operations.",
    "Paging divides memory into fixed-size frames. The TLB caches page table entries.",
]
DOCS = [
    {"doc_id": "a" * 64, "filename": "ml_notes.pdf"},
    {"doc_id": "b" * 64, "filename": "os_notes.pdf"},
    {"doc_id": "c" * 64, "filename": "OPPE 25T3 (1).pdf"},
]


# --------------------------------------------------------------------------- intents
@pytest.mark.parametrize(
    "text",
    ["make notes on ml notes pdf", "make one note on it", "Summarise os notes",
     "give me a summary of the oppe paper", "create a study guide", "write revision notes"],
)  # fmt: skip
def test_notes_requests_are_recognised(text: str) -> None:
    assert is_notes_request(text)


@pytest.mark.parametrize(
    "text", ["What is a semaphore?", "what do my notes say about paging", "explain the TLB"]
)
def test_questions_are_not_notes_requests(text: str) -> None:
    assert not is_notes_request(text)


def test_document_matching_and_resolution() -> None:
    assert match_documents("make notes on ml notes pdf", DOCS) == ["a" * 64]
    assert match_documents("notes for the oppe paper", DOCS) == ["c" * 64]
    assert resolve_notes("What is paging?", DOCS) is None
    named = resolve_notes("make notes on os notes", DOCS)
    assert named is not None and named.doc_ids == ["b" * 64] and not named.ambiguous
    it = resolve_notes("make one note on it", DOCS, focus=["c" * 64])
    assert it is not None and it.doc_ids == ["c" * 64]  # "it" = what was attached last
    unsure = resolve_notes("make notes", DOCS)
    assert unsure is not None and unsure.ambiguous and len(unsure.doc_ids) == 3
    everything = resolve_notes("make notes on all of them", DOCS)
    assert everything is not None and len(everything.doc_ids) == 3 and not everything.ambiguous
    only = resolve_notes("summarise it", DOCS[:1])
    assert only is not None and only.doc_ids == ["a" * 64]


# --------------------------------------------------------------------------- notes
def _notes_events(client, doc_id: str) -> list[dict]:  # type: ignore[no-untyped-def]
    response = client.post("/notes", json={"doc_id": doc_id}, headers=HEADERS)
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_notes_cover_the_whole_document_and_are_cached(tmp_path: Path) -> None:
    fake = FakeGenAI("# OS notes\n\n## Key concepts\n- **Semaphore** (p. 1)")
    client, _, _ = make_client(tmp_path, fake=fake)
    doc_id = client.post(
        "/ingest", files={"file": ("os.pdf", make_pdf(PAGES), "application/pdf")}, headers=HEADERS
    ).json()["doc_id"]

    events = _notes_events(client, doc_id)
    kinds = [e["type"] for e in events]
    assert kinds[:2] == ["sources", "notes"] and kinds[-1] == "done"
    info = events[1]["notes"]
    assert info["file"] == "os.pdf" and info["pages"] == "1-2" and info["truncated"] is False
    assert "Semaphore" in "".join(e["text"] for e in events if e["type"] == "delta")
    assert fake.calls == 1
    prompt = fake.last_prompt or ""
    assert '<page n="1">' in prompt and '<page n="2">' in prompt  # every page, in order
    assert fake.last_config.max_output_tokens == NOTES_MIN_OUTPUT_TOKENS  # 2 short pages

    again = _notes_events(client, doc_id)
    assert again[-1]["cached"] is True and fake.calls == 1  # second time is free


def test_long_documents_are_truncated_honestly(tmp_path: Path) -> None:
    client, _, fake = make_client(
        tmp_path, fake=FakeGenAI("Notes (p. 1)"), notes_max_input_tokens=2000
    )
    long_pages = [("word " * 1500) + f"page {i}" for i in range(4)]
    doc_id = client.post(
        "/ingest",
        files={"file": ("big.pdf", make_pdf(long_pages), "application/pdf")},
        headers=HEADERS,
    ).json()["doc_id"]
    info = _notes_events(client, doc_id)[1]["notes"]
    assert info["truncated"] is True and info["total_pages"] == 4
    assert '<page n="4">' not in (fake.last_prompt or "")


def test_notes_validation_auth_and_unknown_documents(tmp_path: Path) -> None:
    client, _, fake = make_client(tmp_path)
    assert client.post("/notes", json={"doc_id": "a" * 64}).status_code == 401
    assert client.post("/notes", json={"doc_id": "../etc"}, headers=HEADERS).status_code == 422
    events = _notes_events(client, "f" * 64)
    assert events[-1]["type"] == "error" and "no longer in your library" in events[-1]["message"]
    assert fake.calls == 0


# --------------------------------------------------------------------------- delete
def test_delete_removes_document_everywhere(settings: Settings) -> None:
    from app.container import Container

    container = Container(settings)
    container.__dict__["embedder"] = FakeEmbedder()
    pdf = make_pdf(PAGES)
    result = container.pipeline.ingest_bytes(pdf, "os.pdf")
    stored = settings.upload_dir / container.registry.get_document(result.doc_id).stored_name  # type: ignore[union-attr]
    assert stored.exists() and container.vector_store.count() == 2
    assert container.retriever.search("Which cache stores page table entries?").chunks

    assert container.delete_document(result.doc_id) is True
    assert container.registry.list_documents() == [] and container.registry.count_chunks() == 0
    assert container.vector_store.count() == 0 and not stored.exists()
    assert container.retriever.search("Which cache stores page table entries?").chunks == []
    assert container.delete_document(result.doc_id) is False  # already gone
    # deleting is not "remembering": the same file can be added again
    assert container.pipeline.ingest_bytes(pdf, "os.pdf").status == "ingested"


def test_api_delete_auth_validation_and_404(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    doc_id = client.post(
        "/ingest", files={"file": ("os.pdf", make_pdf(PAGES), "application/pdf")}, headers=HEADERS
    ).json()["doc_id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 401
    assert client.delete("/documents/not-a-sha", headers=HEADERS).status_code == 404
    assert client.delete(f"/documents/{doc_id}", headers=HEADERS).json() == {"deleted": True}
    assert client.get("/documents", headers=HEADERS).json() == []
    assert client.delete(f"/documents/{doc_id}", headers=HEADERS).status_code == 404


class _SlowIndex:
    """A vector index whose add_chunks blocks until released (an embedding in flight)."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.added: list[str] = []

    def add_chunks(self, chunks) -> None:  # type: ignore[no-untyped-def]
        self.release.wait(5)
        self.added.extend(c.chunk_id for c in chunks)

    def missing_chunk_ids(self, ids):  # type: ignore[no-untyped-def]
        return set(ids) - set(self.added)


def test_cancel_waits_for_the_running_slice_then_stops(tmp_path: Path) -> None:
    from app.ingestion.chunker import Chunk
    from app.ingestion.registry import DocumentRegistry

    index = _SlowIndex()
    registry = DocumentRegistry(tmp_path / "r.sqlite3")
    indexer = BackgroundIndexer(index, registry, DailyRequestCounter(tmp_path / "c.sqlite3", 1000))
    chunks = [Chunk(f"x-{i}", "x" * 64, "x.pdf", i + 1, i, "text", 1) for i in range(25)]
    indexer.submit("x" * 64, "x.pdf", chunks)
    time.sleep(0.2)  # the worker is now inside the first slice
    threading.Timer(0.3, index.release.set).start()
    indexer.cancel("x" * 64)
    assert len(index.added) == 10  # the running slice finished, nothing after it
    assert indexer.status() == [] and not indexer.busy()
    indexer.stop()


def test_local_backend_notes_and_delete(tmp_path: Path) -> None:
    _, container, _ = make_client(tmp_path, fake=FakeGenAI("Notes (p. 1)"))
    backend = LocalBackend(container.settings, container)
    token = backend.register("noter", "correct horse battery staple")["token"]
    doc_id = backend.ingest(token, "os.pdf", make_pdf(PAGES))["doc_id"]
    events = list(backend.notes_stream(token, doc_id))
    assert events[1]["notes"]["file"] == "os.pdf" and events[-1]["type"] == "done"
    backend.delete_document(token, doc_id)
    assert backend.documents(token) == []
    with pytest.raises(ApiError) as err:
        backend.delete_document(token, doc_id)
    assert err.value.status == 404


def test_notes_length_scales_with_the_document() -> None:
    """BUG-043/044: notes were capped too low (by page count, then by the text's length)."""
    assert notes_output_tokens(2, 12000) == NOTES_MIN_OUTPUT_TOKENS
    assert notes_output_tokens(30, 12000) == 30 * 350
    assert notes_output_tokens(55, 12000) == 12000  # capped by the setting
    assert notes_output_tokens(18, 12000) >= 6000  # the regex PDF stopped at ~2,500 before
    assert notes_output_tokens(55, 300) == 300


def test_notes_prompt_asks_for_full_coverage_without_page_numbers() -> None:
    """BUG-043: "be concise" made the AI stop early. Users asked for no page numbers."""
    rules = NOTES_SYSTEM_PROMPT
    assert "COVER THE WHOLE DOCUMENT" in rules and "last pages" in rules
    assert "table" in rules and "EXACTLY" in rules and "Common mistakes" in rules
    assert "Do NOT write page numbers" in rules and '(p. 3)"' not in rules
    assert "citing pages" not in build_notes_prompt("a.pdf", [(1, "x")], "1")


def _ingest(client) -> str:  # type: ignore[no-untyped-def]
    return client.post(
        "/ingest", files={"file": ("os.pdf", make_pdf(PAGES), "application/pdf")}, headers=HEADERS
    ).json()["doc_id"]


def test_notes_that_hit_the_limit_continue_where_they_stopped(tmp_path: Path) -> None:
    """BUG-044: notes stopped at "## 20. Summary" with a lone "|". Now the rest is fetched."""
    head = "# Notes\n\n## Links\n- **Hard link**: same inode\n\n| A | B"
    first = FakeResponse(head, "MAX_TOKENS", _Usage())
    fake = FakeGenAI([first], [" |\n\n## Quick review\n1. What is an inode?"])
    client, _, _ = make_client(tmp_path, fake=fake)
    doc_id = _ingest(client)

    text = "".join(e["text"] for e in _notes_events(client, doc_id) if e["type"] == "delta")
    assert fake.calls == 2  # one continuation, no more
    assert text.endswith("1. What is an inode?") and "| A | B |" in text
    assert "length limit" not in text
    prompt = fake.last_prompt or ""
    assert "<notes_so_far>" in prompt and "| A | B" in prompt and "Continue the notes" in prompt

    again = "".join(e["text"] for e in _notes_events(client, doc_id) if e["type"] == "delta")
    assert again.strip() == text.strip() and fake.calls == 2  # cached copy is the whole thing


def test_notes_still_cut_after_two_continuations_say_so(tmp_path: Path) -> None:
    cut = [FakeResponse("part\n", "MAX_TOKENS", _Usage())]
    fake = FakeGenAI(list(cut), list(cut), list(cut))
    client, _, _ = make_client(tmp_path, fake=fake)
    text = "".join(
        e["text"] for e in _notes_events(client, _ingest(client)) if e["type"] == "delta"
    )
    assert fake.calls == 3 and "length limit" in text  # 1 request + at most 2 continuations
