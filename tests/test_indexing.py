"""Background indexing: progress, resume, quota pauses, failures, and search while indexing."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion.chunker import Chunk
from app.ingestion.indexing import BackgroundIndexer
from app.ingestion.registry import DocumentRecord, DocumentRegistry, utc_now_iso
from app.llm.base import LLMAuthError, LLMQuotaExhaustedError, LLMRateLimitError
from app.llm.limiter import DailyRequestCounter
from app.retrieval.models import RankedChunk
from app.retrieval.retriever import RetrievalResult
from tests.fakes import FakeVectorIndex


def chunks(doc: str, n: int) -> list[Chunk]:
    return [Chunk(f"{doc}-{i}", doc * 64, f"{doc}.pdf", i + 1, i, f"text {i}", 2) for i in range(n)]


@pytest.fixture
def registry(settings: Settings) -> DocumentRegistry:
    settings.ensure_dirs()
    return DocumentRegistry(settings.sqlite_path)


@pytest.fixture
def counter(tmp_path: Path) -> DailyRequestCounter:
    return DailyRequestCounter(tmp_path / "embed.sqlite3", 1000)


def register(registry: DocumentRegistry, items: list[Chunk]) -> None:
    doc_id = items[0].doc_id
    record = DocumentRecord(doc_id, items[0].source, "x.pdf", len(items), len(items), utc_now_iso())
    registry.add_document(record, items)


def test_job_embeds_everything_in_slices_and_reports_done(
    registry: DocumentRegistry, counter: DailyRequestCounter
) -> None:
    target = FakeVectorIndex()
    indexer = BackgroundIndexer(target, registry, counter)
    indexer.submit("a" * 64, "a.pdf", chunks("a", 75))
    assert indexer.wait_idle(5)
    job = indexer.status()[0]
    assert job["state"] == "done" and job["done"] == 75 and job["percent"] == 100
    assert len(target.added) == 75 and not indexer.busy()
    indexer.stop()


def test_resume_queues_only_chunks_without_vectors(
    registry: DocumentRegistry, counter: DailyRequestCounter
) -> None:
    items = chunks("b", 5)
    register(registry, items)
    target = FakeVectorIndex()
    target.added = ["b-0", "b-1"]  # already embedded before a restart
    indexer = BackgroundIndexer(target, registry, counter, start=False)
    assert indexer.resume_missing() == 3
    indexer.start()
    assert indexer.wait_idle(5)
    assert sorted(target.added) == [f"b-{i}" for i in range(5)]
    indexer.stop()


def test_daily_quota_pauses_until_reset(
    registry: DocumentRegistry, counter: DailyRequestCounter
) -> None:
    target = FakeVectorIndex(fail_with=LLMQuotaExhaustedError("Daily limit reached (embeddings)"))
    indexer = BackgroundIndexer(target, registry, counter)
    indexer.submit("c" * 64, "c.pdf", chunks("c", 3))
    assert indexer.wait_idle(5)
    job = indexer.status()[0]
    assert job["state"] == "paused" and "Keyword search works now" in str(job["message"])
    assert job["retry_at"] == pytest.approx(counter.reset_at().timestamp() + 60)
    assert indexer.busy()  # paused work is still pending
    indexer.stop()


def test_reserve_for_questions_pauses_indexing_early(
    registry: DocumentRegistry, tmp_path: Path
) -> None:
    counter = DailyRequestCounter(tmp_path / "small.sqlite3", 25)
    target = FakeVectorIndex()
    indexer = BackgroundIndexer(target, registry, counter, reserve=20)
    indexer.submit("d" * 64, "d.pdf", chunks("d", 50))
    assert indexer.wait_idle(5)
    job = indexer.status()[0]
    assert job["state"] == "paused" and "processing new notes" in str(job["message"])
    assert target.added == []  # 25 - 10 < 20: questions keep their reserve
    indexer.stop()


def test_rate_limit_schedules_a_retry(
    registry: DocumentRegistry, counter: DailyRequestCounter
) -> None:
    now = [1000.0]
    target = FakeVectorIndex(fail_with=LLMRateLimitError("busy", retry_after=12))
    indexer = BackgroundIndexer(target, registry, counter, clock=lambda: now[0])
    indexer.submit("e" * 64, "e.pdf", chunks("e", 2))
    assert indexer.wait_idle(5)
    job = indexer.status()[0]
    assert job["state"] == "paused" and job["retry_at"] == pytest.approx(1012.0)
    indexer.stop()


def test_bad_key_fails_with_a_clear_message(
    registry: DocumentRegistry, counter: DailyRequestCounter
) -> None:
    indexer = BackgroundIndexer(FakeVectorIndex(fail_with=LLMAuthError("x")), registry, counter)
    indexer.submit("f" * 64, "f.pdf", chunks("f", 2))
    assert indexer.wait_idle(5)
    job = indexer.status()[0]
    assert job["state"] == "failed" and "API key" in str(job["message"])
    indexer.stop()


def test_chunks_still_being_indexed_are_not_refused() -> None:
    chunk = chunks("g", 1)[0]
    unscored = RetrievalResult([RankedChunk(chunk, None, 0.03, None, 1)], None, unscored=True)
    assert unscored.passes(0.56)  # found by keywords, vector pending: let the LLM decide
    low = RetrievalResult([RankedChunk(chunk, 0.3, 0.03, 1, 1)], 0.3, unscored=False)
    assert not low.passes(0.56)
    assert not RetrievalResult([], None, unscored=True).passes(0.56)
