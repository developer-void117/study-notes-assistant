"""Cross-encoder reranking and the cached end-to-end ``Retriever``.

The bi-encoder (embeddings) and BM25 are fast but shallow. The cross-encoder
reads question and chunk *together*, which is far more accurate but too slow to
run over the whole corpus, so it only re-scores the ~20 hybrid candidates.

Scores are raw logits of ``ms-marco-MiniLM-L-6-v2`` (roughly -11 = unrelated,
> 0 = relevant). ``RERANK_SCORE_THRESHOLD`` is compared against the top logit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.config import Settings
from app.logging_config import get_logger
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.models import Candidate, RankedChunk, get_cross_encoder
from app.ttl_cache import TTLCache, normalize_query

log = get_logger(__name__)


class Reranker:
    """Scores (question, chunk) pairs with a cross-encoder."""

    def __init__(self, settings: Settings, model: Any | None = None) -> None:
        self.settings = settings
        self._model = model

    @property
    def model(self) -> Any:
        """The cross-encoder (loaded lazily on first use)."""
        if self._model is None:
            s = self.settings
            self._model = get_cross_encoder(s.reranker_model, s.reranker_model_revision)
        return self._model

    def rerank(self, query: str, candidates: Sequence[Candidate], top_k: int) -> list[RankedChunk]:
        """Return the ``top_k`` candidates by cross-encoder score, best first."""
        if not candidates:
            return []
        import torch  # local import: torch is heavy and only needed here

        scores = self.model.predict(
            [(query, c.chunk.text) for c in candidates],
            activation_fn=torch.nn.Identity(),  # raw logits: stable scale for the threshold
            show_progress_bar=False,
        )
        ranked = sorted(
            zip(candidates, scores, strict=True), key=lambda pair: float(pair[1]), reverse=True
        )
        return [
            RankedChunk(c.chunk, float(score), c.rrf_score, c.vector_rank, c.bm25_rank)
            for c, score in ranked[:top_k]
        ]


@dataclass(frozen=True)
class RetrievalResult:
    """Final retrieval output for one question."""

    chunks: list[RankedChunk]
    top_score: float | None  # None when nothing was retrieved at all

    def passes(self, threshold: float) -> bool:
        """True if the best chunk is relevant enough to answer from."""
        return self.top_score is not None and self.top_score >= threshold


class Retriever:
    """hybrid search -> rerank, with an in-memory result cache.

    Cache key = (normalised question, index generation), so any new ingest
    automatically invalidates stale results.
    """

    def __init__(
        self,
        settings: Settings,
        hybrid: HybridRetriever,
        reranker: Reranker,
        cache: TTLCache[RetrievalResult] | None = None,
    ) -> None:
        self.settings = settings
        self.hybrid = hybrid
        self.reranker = reranker
        self.cache: TTLCache[RetrievalResult] = cache or TTLCache(maxsize=256, ttl_seconds=3600)

    def search(self, query: str) -> RetrievalResult:
        """Return the top reranked chunks for ``query``."""
        key = (normalize_query(query), self.hybrid.registry.generation())
        cached = self.cache.get(key)
        if cached is not None:
            log.info("retrieval_cache_hit")
            return cached
        s = self.settings
        candidates = self.hybrid.retrieve(query, s.retrieval_top_k)
        ranked = self.reranker.rerank(query, candidates, s.rerank_top_k)
        result = RetrievalResult(ranked, ranked[0].score if ranked else None)
        self.cache.set(key, result)
        log.info(
            "retrieval_done",
            candidates=len(candidates),
            returned=len(ranked),
            top_score=round(result.top_score, 3) if result.top_score is not None else None,
        )
        return result
