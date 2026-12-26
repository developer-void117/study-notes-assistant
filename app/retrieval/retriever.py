"""The cached end-to-end ``Retriever``: hybrid search -> top-k context + relevance gate.

Ranking comes from reciprocal rank fusion of BM25 and vector search. Each selected chunk
also gets its cosine similarity to the question (Gemini embeddings, unit length), and the
best similarity is what ``RELEVANCE_THRESHOLD`` is compared against: below it the service
answers "Not found in your notes" without calling the LLM.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection
from dataclasses import dataclass

from app.config import Settings
from app.logging_config import get_logger
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.models import RankedChunk
from app.retrieval.vector_store import BaseVectorStore
from app.ttl_cache import TTLCache, normalize_query

log = get_logger(__name__)


@dataclass(frozen=True)
class RetrievalResult:
    """Final retrieval output for one question."""

    chunks: list[RankedChunk]
    top_score: float | None  # best known cosine similarity; None when none is known
    unscored: bool = False  # some chunks have no vector yet (still being indexed)

    def passes(self, threshold: float) -> bool:
        """True if the best chunk is relevant enough to answer from.

        While a document is still being embedded, its chunks (found by keyword search)
        have no similarity yet; they are let through and the prompt's own "Not found"
        rule decides, rather than refusing questions about a file just uploaded.
        """
        if self.top_score is not None and self.top_score >= threshold:
            return True
        return self.unscored and bool(self.chunks)


class Retriever:
    """hybrid search -> top-k with similarity scores, with an in-memory result cache.

    Cache key = (normalised question, index generation), so any new ingest
    automatically invalidates stale results.
    """

    def __init__(
        self,
        settings: Settings,
        hybrid: HybridRetriever,
        vector_store: BaseVectorStore,
        cache: TTLCache[RetrievalResult] | None = None,
    ) -> None:
        self.settings = settings
        self.hybrid = hybrid
        self.vector_store = vector_store
        self.cache: TTLCache[RetrievalResult] = cache or TTLCache(maxsize=256, ttl_seconds=3600)

    def search(self, query: str, doc_ids: Collection[str] | None = None) -> RetrievalResult:
        """Return the top chunks for ``query`` (only from ``doc_ids`` if given)."""
        scope = (
            None
            if doc_ids is None
            else hashlib.sha256("\n".join(sorted(doc_ids)).encode("utf-8")).hexdigest()
        )
        key = (
            normalize_query(query),
            scope,
            self.hybrid.registry.generation(),
            getattr(self.vector_store, "version", 0),
        )
        cached = self.cache.get(key)
        if cached is not None:
            log.info("retrieval_cache_hit")
            return cached
        s = self.settings
        candidates = self.hybrid.retrieve(query, s.retrieval_top_k, doc_ids)
        top = candidates[: s.context_top_k]
        sims = self.vector_store.similarities(query, [c.chunk.chunk_id for c in top])
        ranked = [
            RankedChunk(
                c.chunk, sims.get(c.chunk.chunk_id), c.rrf_score, c.vector_rank, c.bm25_rank
            )
            for c in top
        ]
        known = [r.score for r in ranked if r.score is not None]
        result = RetrievalResult(
            ranked, max(known, default=None), unscored=len(known) < len(ranked)
        )
        self.cache.set(key, result)
        log.info(
            "retrieval_done",
            candidates=len(candidates),
            returned=len(ranked),
            top_score=round(result.top_score, 3) if result.top_score is not None else None,
        )
        return result
