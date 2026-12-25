"""Gemini embeddings: batching, caching, normalisation, quota and error handling (SDK faked)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from app.config import Settings
from app.llm.base import LLMModelError, LLMQuotaExhaustedError, LLMRateLimitError
from app.llm.embeddings import EmbeddingCache, GeminiEmbedder, estimate_tokens, normalize
from app.llm.limiter import DailyRequestCounter, QuotaGuard, RateLimiter
from tests.fakes import FakeGenAI, api_error


@pytest.fixture
def counter(tmp_path: Path) -> DailyRequestCounter:
    return DailyRequestCounter(
        tmp_path / "embed_usage.sqlite3", 5, label="Daily limit reached (embeddings)"
    )


def make(
    settings: Settings,
    counter: DailyRequestCounter,
    fake: FakeGenAI,
    tmp_path: Path,
    cache: bool = True,
    sleeps: list[float] | None = None,
) -> GeminiEmbedder:
    guard = QuotaGuard(RateLimiter(1000, 10**7), counter, max_wait=0)
    return GeminiEmbedder(
        settings,
        guard,
        EmbeddingCache(tmp_path / "cache.sqlite3") if cache else None,
        sdk_client=fake,
        sleep=(sleeps if sleeps is not None else []).append,
        jitter=lambda: 0.0,
    )


def test_normalize_and_estimate() -> None:
    assert normalize([3.0, 4.0]) == pytest.approx([0.6, 0.8])
    assert normalize([0.0, 0.0]) == [0.0, 0.0]
    assert estimate_tokens("x" * 45) == 11


def test_documents_are_batched_normalised_and_tagged(
    settings: Settings, counter: DailyRequestCounter, tmp_path: Path
) -> None:
    fake = FakeGenAI()
    s = settings.model_copy(update={"gemini_embed_batch_size": 2})
    vectors = make(s, counter, fake, tmp_path).embed_documents(["a cat", "a dog", "a cow"])
    assert [len(b) for b in fake.embed_batches] == [2, 1]  # at most 2 texts per request
    assert all(math.isclose(sum(x * x for x in v), 1.0, rel_tol=1e-6) for v in vectors)
    assert fake.last_embed_config.task_type == "RETRIEVAL_DOCUMENT"
    assert fake.last_embed_config.output_dimensionality == 768
    assert counter.snapshot().requests_used == 3  # Google counts each TEXT (BUG-020)


def test_batches_respect_the_tpm_budget(
    settings: Settings, counter: DailyRequestCounter, tmp_path: Path
) -> None:
    fake = FakeGenAI()
    s = settings.model_copy(update={"gemini_embed_tpm": 1000})  # budget: 900 est. tokens
    texts = [f"chunk {i} " + "word " * 500 for i in range(3)]  # ~556 est. tokens each
    make(s, counter, fake, tmp_path).embed_documents(texts)
    assert [len(b) for b in fake.embed_batches] == [1, 1, 1]


def test_cache_avoids_paying_twice_and_separates_tasks(
    settings: Settings, counter: DailyRequestCounter, tmp_path: Path
) -> None:
    fake = FakeGenAI()
    embedder = make(settings, counter, fake, tmp_path)
    first = embedder.embed_documents(["paging", "frames", "paging"])
    assert fake.embed_batches == [["paging", "frames"]]  # duplicates embedded once
    again = embedder.embed_documents(["frames", "paging"])
    assert fake.embed_calls == 1 and again == [first[1], first[0]]
    embedder.embed_query("paging")  # same text, different task: a separate vector
    assert fake.embed_calls == 2
    assert fake.last_embed_config.task_type == "RETRIEVAL_QUERY"
    # A new process (new embedder, same SQLite file) still hits the cache.
    make(settings, counter, fake, tmp_path).embed_documents(["paging"])
    assert fake.embed_calls == 2


def test_429_is_retried_with_the_server_delay(
    settings: Settings, counter: DailyRequestCounter, tmp_path: Path
) -> None:
    fake = FakeGenAI()
    fake.embed_script = [api_error(429, "RESOURCE_EXHAUSTED", "slow down", "7s")]
    sleeps: list[float] = []
    make(settings, counter, fake, tmp_path, sleeps=sleeps).embed_query("hello")
    assert fake.embed_calls == 2 and sleeps == [7.0]
    assert counter.snapshot().requests_used == 2  # the retry was a real request too


def test_daily_quota_from_google_stops_further_calls(
    settings: Settings, counter: DailyRequestCounter, tmp_path: Path
) -> None:
    fake = FakeGenAI()
    fake.embed_script = [
        api_error(429, "RESOURCE_EXHAUSTED", "quota", quota_id="EmbedContentRequestsPerDay")
    ]
    embedder = make(settings, counter, fake, tmp_path)
    with pytest.raises(LLMQuotaExhaustedError, match=r"Daily limit reached \(embeddings\)"):
        embedder.embed_query("hello")
    with pytest.raises(LLMQuotaExhaustedError):
        embedder.embed_query("another question")
    assert fake.embed_calls == 1  # the second question never reached Google


def test_batch_larger_than_remaining_quota_is_refused(settings: Settings, tmp_path: Path) -> None:
    counter = DailyRequestCounter(tmp_path / "u.sqlite3", 2)
    fake = FakeGenAI()
    with pytest.raises(LLMQuotaExhaustedError):
        make(settings, counter, fake, tmp_path, cache=False).embed_documents(["a1", "b2", "c3"])
    assert fake.embed_calls == 0 and counter.snapshot().requests_used == 0


def test_local_daily_cap_is_enforced(settings: Settings, tmp_path: Path) -> None:
    counter = DailyRequestCounter(tmp_path / "u.sqlite3", 1)
    embedder = make(settings, counter, FakeGenAI(), tmp_path, cache=False)
    embedder.embed_query("one")
    with pytest.raises(LLMQuotaExhaustedError):
        embedder.embed_query("two")


def test_rate_limit_after_retries_fails_cleanly(
    settings: Settings, counter: DailyRequestCounter, tmp_path: Path
) -> None:
    fake = FakeGenAI()
    fake.embed_script = [api_error(429, "RESOURCE_EXHAUSTED", "slow", "1s")] * 4
    s = settings.model_copy(update={"gemini_max_retries": 3})
    with pytest.raises(LLMRateLimitError):
        make(s, counter, fake, tmp_path).embed_query("hello")
    assert fake.embed_calls == 4  # 1 try + 3 retries, then give up


def test_vector_count_mismatch_is_a_model_error(
    settings: Settings, counter: DailyRequestCounter, tmp_path: Path
) -> None:
    """gemini-embedding-2 merges a list of texts into ONE vector: must not be accepted."""
    fake = FakeGenAI()
    fake.embed_script = [1]
    with pytest.raises(LLMModelError, match="1 vectors for 2 texts"):
        make(settings, counter, fake, tmp_path).embed_documents(["a one", "b two"])
