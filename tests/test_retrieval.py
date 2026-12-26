"""Retrieval: RRF fusion, BM25, hybrid search, vector store, relevance gate, caches.

Embeddings come from a deterministic fake (no model, no API); Chroma is real.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from app.config import Settings
from app.ingestion.chunker import Chunk
from app.ingestion.registry import DocumentRecord, DocumentRegistry, utc_now_iso
from app.retrieval.bm25 import BM25Index, tokenize
from app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from app.retrieval.retriever import RetrievalResult, Retriever
from app.retrieval.vector_store import VectorStore, collection_name
from app.ttl_cache import TTLCache
from tests.fakes import FakeEmbedder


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

    def search(self, query: str, k: int, doc_ids=None) -> list[tuple[str, float]]:  # type: ignore[no-untyped-def]
        self.calls += 1
        return [(cid, 1.0 / (i + 1)) for i, cid in enumerate(self.ids[:k])]


class FixedSimilarities:
    """Stands in for the vector store's ``similarities`` (counts calls)."""

    def __init__(self, sims: dict[str, float]) -> None:
        self.sims = sims
        self.calls = 0

    def similarities(self, query: str, ids: Sequence[str]) -> dict[str, float]:
        self.calls += 1
        return {i: self.sims[i] for i in ids if i in self.sims}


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


def test_library_search_uses_a_small_per_library_index(registry: DocumentRegistry) -> None:
    """Multi-user speed: one user's search never builds or scores other users' chunks."""
    a, c = "a" * 64, "c" * 64
    add_doc(registry, "a", ["semaphores and monitors", "paging and frames"])
    add_doc(registry, "b", ["semaphores in another user's notes"])
    index = BM25Index(registry)
    assert [cid for cid, _ in index.search("semaphores", 5, doc_ids={a})] == ["a-0"]
    assert index._bm25 is None  # the all-users index was never built
    cached = index._libraries[frozenset({a})]
    index.search("paging", 5, doc_ids={a})
    assert index._libraries[frozenset({a})] is cached  # reused, not rebuilt
    add_doc(registry, "c", ["semaphores again"])  # someone uploads: libraries refresh
    found = {cid for cid, _ in index.search("semaphores", 5, doc_ids={a, c})}
    assert found == {"a-0", "c-0"}
    assert index.search("semaphores", 5, doc_ids=set()) == []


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


def test_retriever_scores_top_k_and_gates_on_best_similarity(
    settings: Settings, registry: DocumentRegistry
) -> None:
    add_doc(registry, "a", ["alpha", "beta", "gamma"])
    hybrid = HybridRetriever(FixedSearcher(["a-0", "a-1", "a-2"]), FixedSearcher([]), registry)
    sims = FixedSimilarities({"a-0": 0.40, "a-1": 0.71, "a-2": 0.30})
    s = settings.model_copy(update={"context_top_k": 2})
    result = Retriever(s, hybrid, sims).search("q")  # type: ignore[arg-type]
    assert [r.chunk.chunk_id for r in result.chunks] == ["a-0", "a-1"]  # RRF order, top 2
    assert result.top_score == pytest.approx(0.71)  # best similarity among the context
    assert result.passes(0.56) and not result.passes(0.8)


def test_retriever_caches_results_until_new_ingest(
    settings: Settings, registry: DocumentRegistry
) -> None:
    add_doc(registry, "a", ["alpha text", "beta text"])
    vector = FixedSearcher(["a-0", "a-1"])
    hybrid = HybridRetriever(vector, FixedSearcher([]), registry)
    retriever = Retriever(settings, hybrid, FixedSimilarities({"a-0": 0.9}))  # type: ignore[arg-type]

    first = retriever.search("alpha")
    again = retriever.search("  ALPHA ")  # normalised to the same cache key
    assert again is first and vector.calls == 1

    add_doc(registry, "b", ["gamma"])  # generation bump invalidates the cache
    retriever.search("alpha")
    assert vector.calls == 2


def test_retrieval_result_threshold() -> None:
    assert RetrievalResult([], None).passes(-1.0) is False
    result = RetrievalResult([], 0.6)
    assert result.passes(0.56) and not result.passes(0.7)


# --------------------------------------------------------------------------- vector store
def test_vector_store_search_similarities_and_query_cache(
    settings: Settings, registry: DocumentRegistry
) -> None:
    chunks = add_doc(
        registry, "a", ["semaphores and monitors", "paging frames tables", "photosynthesis light"]
    )
    embedder = FakeEmbedder()
    store = VectorStore(settings, embedder=embedder)
    store.add_chunks(chunks)
    assert store.count() == 3 and embedder.document_calls == 1  # one batched call

    hits = store.search("paging frames", 2)
    assert hits[0][0] == "a-1" and hits[0][1] > hits[1][1]
    sims = store.similarities("paging frames", ["a-1", "a-2"])
    assert sims["a-1"] == pytest.approx(hits[0][1], abs=1e-4)
    assert sims["a-1"] > 0.5 > sims["a-2"]
    assert embedder.query_calls == 1  # same question: embedded once (in-memory cache)


def test_vector_store_uses_one_collection_per_embedding_space(settings: Settings) -> None:
    assert collection_name(settings) == "chunks-gemini-embedding-001-768"
    other = settings.model_copy(update={"gemini_embedding_dim": 3072})
    assert collection_name(other) != collection_name(settings)


def test_vector_store_drops_legacy_local_collection_and_resyncs(
    settings: Settings, registry: DocumentRegistry
) -> None:
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    legacy = chromadb.PersistentClient(
        path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    legacy.get_or_create_collection("chunks")  # old MiniLM vectors (384-d)
    add_doc(registry, "a", ["one thing", "another thing"])

    store = VectorStore(settings, embedder=FakeEmbedder())
    names = {getattr(c, "name", c) for c in store._client.list_collections()}
    assert "chunks" not in names
    assert store.sync_from_registry(registry) == 2  # re-embedded from SQLite, no PDF needed
    assert store.sync_from_registry(registry) == 0


def test_vector_store_creates_embedder_lazily(settings: Settings) -> None:
    created: list[FakeEmbedder] = []

    def factory() -> FakeEmbedder:
        created.append(FakeEmbedder())
        return created[-1]

    store = VectorStore(settings, embedder_factory=factory)
    assert created == []  # app starts without touching Gemini
    store.embed_query("hello")
    store.embed_query("other")
    assert len(created) == 1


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


# --------------------------------------------------------------------------- end to end
def test_end_to_end_with_fake_embeddings(settings: Settings) -> None:
    from app.container import Container
    from tests.pdf_utils import make_pdf

    container = Container(settings)
    container.__dict__["embedder"] = FakeEmbedder()
    pages = [
        "A semaphore is an integer accessed only through atomic wait and signal operations.",
        "Paging divides memory into fixed-size frames. The TLB caches page table entries.",
        "Photosynthesis converts light energy into chemical energy in chloroplasts.",
    ]
    container.pipeline.ingest_bytes(make_pdf(pages), "notes.pdf")

    result = container.retriever.search("Which cache stores page table entries?")
    assert result.chunks[0].chunk.page == 2
    by_page = {r.chunk.page: r.score for r in result.chunks}
    assert result.top_score == by_page[2]  # the relevant page is also the most similar
    assert by_page[2] > by_page.get(3, 0.0)
