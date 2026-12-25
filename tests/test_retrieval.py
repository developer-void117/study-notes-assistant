"""Retrieval: RRF fusion, BM25 cache invalidation, hybrid search, reranker, retrieval cache.

Fast tests use fake searchers/models; tests marked ``slow`` load the real local models.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from app.config import Settings
from app.ingestion.chunker import Chunk
from app.ingestion.registry import DocumentRecord, DocumentRegistry, utc_now_iso
from app.retrieval.bm25 import BM25Index, tokenize
from app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from app.retrieval.models import Candidate
from app.retrieval.reranker import Reranker, RetrievalResult, Retriever
from app.ttl_cache import TTLCache


# --------------------------------------------------------------------------- helpers
def add_doc(registry: DocumentRegistry, doc: str, texts: Sequence[str]) -> list[Chunk]:
    doc_id = doc * 64
    chunks = [
        Chunk(f"{doc}-{i}", doc_id, f"{doc}.pdf", i + 1, i, t, len(t.split()))
        for i, t in enumerate(texts)
    ]
    registry.add_document(
        DocumentRecord(doc_id, f"{doc}.pdf", "x.pdf", len(texts), len(texts), utc_now_iso()), chunks
    )
    return chunks


class FixedSearcher:
    def __init__(self, ids: list[str]) -> None:
        self.ids = ids
        self.calls = 0

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        self.calls += 1
        return [(cid, 1.0 / (i + 1)) for i, cid in enumerate(self.ids[:k])]


class KeywordOverlapModel:
    """Fake cross-encoder: score = number of query words found in the chunk."""

    def predict(self, pairs, **_kwargs):  # type: ignore[no-untyped-def]
        return [float(sum(w in text.lower() for w in q.lower().split())) for q, text in pairs]


@pytest.fixture
def registry(settings: Settings) -> DocumentRegistry:
    settings.ensure_dirs()
    return DocumentRegistry(settings.sqlite_path)


# --------------------------------------------------------------------------- RRF
def test_rrf_rewards_documents_ranked_well_in_both_lists() -> None:
    # "b" is 2nd in both lists; "a" and "d" are 1st in only one list each.
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["d", "b", "e"]], k=60)
    ids = [doc for doc, _ in fused]
    assert ids[0] == "b"  # 2/62 beats 1/61 (BUG-006: earlier data made "c" win by 1e-5)
    assert set(ids) == {"a", "b", "c", "d", "e"}
    assert fused[0][1] == pytest.approx(2 / 62)


def test_rrf_exact_scores_and_deterministic_ties() -> None:
    fused = reciprocal_rank_fusion([["x", "y"], ["y", "x"]], k=1)
    assert fused == [("x", pytest.approx(1 / 2 + 1 / 3)), ("y", pytest.approx(1 / 2 + 1 / 3))]


def test_rrf_handles_empty_lists_and_validates_k() -> None:
    assert reciprocal_rank_fusion([[], []]) == []
    assert [d for d, _ in reciprocal_rank_fusion([["a"], []])] == ["a"]
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)


# --------------------------------------------------------------------------- BM25
def test_tokenize_drops_stopwords_and_keeps_acronyms() -> None:
    assert tokenize("What is the PCB in C++?") == ["pcb", "c++"]


def test_bm25_finds_exact_terms_and_ignores_empty_corpus(registry: DocumentRegistry) -> None:
    index = BM25Index(registry)
    assert index.search("anything", 5) == []  # empty corpus must not crash
    add_doc(registry, "a", ["The PCB stores registers", "Paging uses frames", "TLB is a cache"])
    assert index.search("PCB registers", 5)[0][0] == "a-0"


def test_bm25_scores_terms_present_in_half_the_corpus(registry: DocumentRegistry) -> None:
    """Regression test for BUG-005: Okapi IDF made such terms score 0 (dropped)."""
    add_doc(registry, "a", ["deadlock and the banker", "paging and frames"])
    results = BM25Index(registry).search("banker", 5)
    assert results and results[0][0] == "a-0" and results[0][1] > 0


def test_bm25_rebuilds_only_when_generation_changes(registry: DocumentRegistry) -> None:
    add_doc(registry, "a", ["semaphores and monitors"])
    index = BM25Index(registry)
    index.search("semaphores", 5)
    first_bm25 = index._bm25
    index.search("monitors", 5)
    assert index._bm25 is first_bm25  # cached, not rebuilt
    add_doc(registry, "b", ["deadlock and the banker"])
    assert index.search("banker", 5)[0][0] == "b-0"  # new doc visible after ingest
    assert index._bm25 is not first_bm25


# --------------------------------------------------------------------------- hybrid + rerank
def test_hybrid_fuses_and_attaches_chunks(registry: DocumentRegistry) -> None:
    add_doc(registry, "a", ["one", "two", "three"])
    hybrid = HybridRetriever(
        FixedSearcher(["a-0", "a-1", "ghost"]), FixedSearcher(["a-2", "a-1"]), registry
    )
    candidates = hybrid.retrieve("q", top_k=10)
    assert candidates[0].chunk.chunk_id == "a-1"
    assert candidates[0].vector_rank == 2 and candidates[0].bm25_rank == 2
    assert "ghost" not in {c.chunk.chunk_id for c in candidates}  # orphan vector ignored


def test_reranker_orders_by_model_score(settings: Settings) -> None:
    chunk = lambda cid, text: Chunk(cid, "d", "f.pdf", 1, 0, text, 1)  # noqa: E731
    candidates = [
        Candidate(chunk("1", "nothing relevant"), 0.03, 1, None),
        Candidate(chunk("2", "deadlock needs circular wait"), 0.02, 2, 1),
    ]
    ranked = Reranker(settings, model=KeywordOverlapModel()).rerank(
        "circular wait deadlock", candidates, top_k=1
    )
    assert [r.chunk.chunk_id for r in ranked] == ["2"]
    assert ranked[0].score == 3.0


def test_retriever_caches_results_until_new_ingest(
    settings: Settings, registry: DocumentRegistry
) -> None:
    add_doc(registry, "a", ["alpha text", "beta text"])
    vector = FixedSearcher(["a-0", "a-1"])
    hybrid = HybridRetriever(vector, FixedSearcher([]), registry)
    retriever = Retriever(settings, hybrid, Reranker(settings, model=KeywordOverlapModel()))

    first = retriever.search("alpha")
    again = retriever.search("  ALPHA ")  # normalised to the same cache key
    assert again is first and vector.calls == 1

    add_doc(registry, "b", ["gamma"])  # generation bump invalidates the cache
    retriever.search("alpha")
    assert vector.calls == 2


def test_retrieval_result_threshold() -> None:
    assert RetrievalResult([], None).passes(-100) is False
    result = RetrievalResult([], 1.5)
    assert result.passes(1.0) and not result.passes(2.0)


# --------------------------------------------------------------------------- TTL cache
def test_ttl_cache_expires_and_evicts_lru() -> None:
    now = [0.0]
    cache: TTLCache[int] = TTLCache(maxsize=2, ttl_seconds=10, clock=lambda: now[0])
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # "a" is now most recently used
    cache.set("c", 3)  # evicts "b"
    assert cache.get("b") is None and cache.get("c") == 3
    now[0] = 11
    assert cache.get("a") is None  # expired
    assert cache.hits == 2 and cache.misses == 2


# --------------------------------------------------------------------------- real models
@pytest.mark.slow
def test_end_to_end_with_real_models(settings: Settings) -> None:
    from app.container import Container
    from tests.pdf_utils import make_pdf

    container = Container(settings)
    pages = [
        "A semaphore is an integer accessed only through atomic wait and signal operations.",
        "Paging divides memory into fixed-size frames. The TLB caches page table entries.",
        "Photosynthesis converts light energy into chemical energy in chloroplasts.",
    ]
    container.pipeline.ingest_bytes(make_pdf(pages), "notes.pdf")

    result = container.retriever.search("What caches page-table entries?")
    assert result.chunks[0].chunk.page == 2
    assert result.passes(settings.rerank_score_threshold)

    off_topic = container.retriever.search("Who won the football world cup in 2018?")
    assert not off_topic.passes(settings.rerank_score_threshold)
