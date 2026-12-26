"""Hybrid retrieval: BM25 + vector search combined with Reciprocal Rank Fusion (RRF).

RRF scores each document by ``sum(1 / (k + rank))`` over the result lists it
appears in. It uses only ranks, so the incompatible score scales of BM25
(unbounded) and cosine similarity (-1..1) never need to be normalised.
``k = 60`` is the value from the original paper (Cormack et al., 2009).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from typing import Protocol

from app.ingestion.registry import DocumentRegistry
from app.logging_config import get_logger
from app.retrieval.models import Candidate

log = get_logger(__name__)


class Searcher(Protocol):
    """Anything returning ranked ``(chunk_id, score)`` pairs."""

    def search(
        self, query: str, k: int, doc_ids: Collection[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return up to ``k`` results, best first (only from ``doc_ids`` if given)."""
        ...


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Fuse ranked id lists into one list of ``(id, rrf_score)``, best first.

    Ties are broken by first appearance, which keeps the output deterministic.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    scores: dict[str, float] = defaultdict(float)
    first_seen: dict[str, int] = {}
    order = 0
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
            if doc_id not in first_seen:
                first_seen[doc_id] = order
                order += 1
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))


class HybridRetriever:
    """Runs vector and BM25 search and fuses the two rankings."""

    def __init__(
        self,
        vector: Searcher,
        keyword: Searcher,
        registry: DocumentRegistry,
        rrf_k: int = 60,
    ) -> None:
        self.vector = vector
        self.keyword = keyword
        self.registry = registry
        self.rrf_k = rrf_k

    def retrieve(
        self, query: str, top_k: int, doc_ids: Collection[str] | None = None
    ) -> list[Candidate]:
        """Return up to ``top_k`` fused candidates with their chunks attached.

        ``doc_ids`` restricts both searches to one user's library (None: everything).
        """
        if doc_ids is not None and not doc_ids:
            return []  # an empty library: nothing to search, no embedding request
        vector_ids = [cid for cid, _ in self.vector.search(query, top_k, doc_ids)]
        bm25_ids = [cid for cid, _ in self.keyword.search(query, top_k, doc_ids)]
        fused = reciprocal_rank_fusion([vector_ids, bm25_ids], k=self.rrf_k)[:top_k]
        chunks = self.registry.get_chunks([cid for cid, _ in fused])
        vector_rank = {cid: i for i, cid in enumerate(vector_ids, start=1)}
        bm25_rank = {cid: i for i, cid in enumerate(bm25_ids, start=1)}
        log.debug("hybrid_search", vector=len(vector_ids), bm25=len(bm25_ids), fused=len(fused))
        return [
            Candidate(chunks[cid], score, vector_rank.get(cid), bm25_rank.get(cid))
            for cid, score in fused
            if cid in chunks  # a vector without a registry row (orphan) is ignored
        ]
